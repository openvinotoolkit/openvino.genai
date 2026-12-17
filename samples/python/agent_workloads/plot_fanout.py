# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Draws a fan-out_benchmark.py JSON result: one row per configuration.

Left: per agent, the time from submission to the first token; a dashed line marks when all agents finished.
Right: per agent, the prompt tokens restored from the prefix cache and the tokens computed, with the end of the
shared prefix and the positions where a linear-attention state is saved.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

KV_BLOCK_SIZE = 32  # CPU KV cache block size; a state is saved every KV_BLOCK_SIZE * multiplier tokens


def describe(run: dict) -> str:
    if not run["share_in_flight_prefix"]:
        return "Sharing off (prefix caching on)"
    multiplier = run["cache_interval_multiplier"]
    if multiplier is None:
        return "Sharing on, model's default state spacing"
    return f"Sharing on, state saved every {KV_BLOCK_SIZE * multiplier} tokens (multiplier {multiplier})"


def change(value: float, reference: float) -> str:
    return "" if reference == 0 or value == reference else f" ({(value - reference) / reference:+.0%})"


def draw(result: dict, out: Path, run_labels: list[str] | None = None, title: str | None = None) -> None:
    """Draws the runs of a fanout_benchmark.py result to @out."""
    runs = {r["label"]: r for r in result["runs"]}
    labels = run_labels or list(runs)
    selected = [runs[label] for label in labels]
    reference = result["runs"][0]
    shared_prefix = result["shared_prefix"]
    n_agents = len(reference["agents"])

    def totals(run):
        computed = sum(a["prompt_len"] - a["hit"] for a in run["agents"])
        reused = sum(a["hit"] for a in run["agents"])
        mean_ttft = sum(a["first_token_s"] for a in run["agents"]) / n_agents
        return computed, reused, mean_ttft

    ref_computed, _, ref_ttft = totals(reference)
    max_time = max(r["wall_s"] for r in selected) * 1.12
    max_prompt = max(a["prompt_len"] for r in selected for a in r["agents"])

    fig, axes = plt.subplots(
        len(selected),
        2,
        figsize=(15, 1.0 + 0.55 * n_agents * len(selected) + 0.6 * len(selected)),
        gridspec_kw={"width_ratios": [1, 1]},
        squeeze=False,
        layout="constrained",
    )
    agent_rows = list(range(n_agents))[::-1]
    for row, run in enumerate(selected):
        ax_time, ax_prompt = axes[row]
        computed, reused, mean_ttft = totals(run)
        ax_time.set_title(
            f"{describe(run)}\nmean time to first token {mean_ttft:.1f} s{change(mean_ttft, ref_ttft)}, "
            f"all agents done after {run['wall_s']:.1f} s{change(run['wall_s'], reference['wall_s'])}",
            loc="left",
            fontsize=10,
        )
        ax_prompt.set_title(
            f"shared prefix {shared_prefix} tokens of {min(a['prompt_len'] for a in run['agents'])}+ per prompt\n"
            f"prompt tokens computed {computed}{change(computed, ref_computed)}, "
            f"restored from the prefix cache {reused} (all agents)",
            loc="left",
            fontsize=10,
        )
        for y, agent in zip(agent_rows, run["agents"]):
            ttft = agent["first_token_s"]
            ax_time.barh(y, ttft, color="tab:blue", height=0.6)
            ax_time.plot(ttft, y, "o", color="black", markersize=4)
            ax_time.text(ttft + max_time * 0.01, y, f"{ttft:.1f} s", va="center", fontsize=9)

            ax_prompt.barh(y, agent["hit"], color="tab:green", height=0.6)
            ax_prompt.barh(y, agent["prompt_len"] - agent["hit"], left=agent["hit"], color="tab:orange", height=0.6)
            note = f"restored {agent['hit']}" if agent["hit"] else "computed all"
            ax_prompt.text(agent["prompt_len"] + max_prompt * 0.01, y, note, va="center", fontsize=9)
        ax_time.axvline(run["wall_s"], color="gray", linestyle="--", linewidth=1)
        ax_time.set_xlim(0, max_time)
        ax_prompt.axvline(shared_prefix, color="black", linestyle="--", linewidth=1.2)
        if run["share_in_flight_prefix"] and run["cache_interval_multiplier"]:
            interval = KV_BLOCK_SIZE * run["cache_interval_multiplier"]
            for position in range(interval, max_prompt + 1, interval):
                ax_prompt.axvline(position, color="tab:purple", linestyle=":", linewidth=1)
        ax_prompt.set_xlim(0, max_prompt * 1.22)
        for ax in (ax_time, ax_prompt):
            ax.set_yticks(agent_rows)
            ax.set_yticklabels([f"agent {i}" for i in range(n_agents)])
    axes[-1][0].set_xlabel("time since all agents were submitted, s")
    axes[-1][1].set_xlabel("prompt tokens")

    fig.legend(
        handles=[
            Patch(color="tab:blue", label="submitted, no token yet (queued, waiting or computing the prompt)"),
            Line2D([], [], marker="o", color="black", linestyle="", markersize=4, label="first token"),
            Line2D([], [], color="gray", linestyle="--", label="all agents finished"),
            Patch(color="tab:green", label="prompt tokens restored from the prefix cache"),
            Patch(color="tab:orange", label="prompt tokens computed"),
            Line2D([], [], color="black", linestyle="--", label=f"end of the shared prefix ({shared_prefix} tokens)"),
            Line2D([], [], color="tab:purple", linestyle=":", label="saved linear-attention state"),
        ],
        loc="outside lower center",
        ncol=3,
        fontsize=9,
        frameon=False,
    )
    model = Path(result["model"]).name
    fig.suptitle(
        title
        or f"{model}: {n_agents} agents start together with the same {shared_prefix}-token system prompt and tools",
        fontsize=12,
    )
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", help="labels of the runs to draw, in order (default: all)")
    ap.add_argument("--title", help="figure title (default: model directory name)")
    args = ap.parse_args()
    draw(json.loads(args.result.read_text()), args.out, args.runs, args.title)


if __name__ == "__main__":
    main()
