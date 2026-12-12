# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Draws the prompt of every request recorded by hybrid_checkpoint_workload.py, one column per run.

Each bar is a request's prompt: tokens restored from the prefix cache, tokens an earlier request computed but this
one computed again because no linear-attention state was saved at that position, and new tokens. Dashed lines are
the positions INTERVAL mode saves the state at; triangles are the message boundaries of the prompt, rounded down to a
KV block, where MESSAGE_BOUNDARY mode saves it. The time to first token is written after each bar.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Segment -> (legend label, color, hatch). The colors follow visualize_scheduler_trace.py.
SEGMENTS = {
    "reused": ("restored from prefix cache", "#2ca02c", None),
    "recomputed": ("cached earlier, computed again: no saved state", "#ff7f0e", "///"),
    "new": ("new prompt tokens", "#1f77b4", None),
}
# The KV block size MESSAGE_BOUNDARY rounds a boundary down to, as in hybrid_checkpoint_workload.py.
KV_BLOCK_SIZE = 32
BOUNDARY_MARKER = {"marker": "v", "color": "black", "markersize": 6}
WORKLOAD_LABELS = {
    "chat_append_generated": "chat",
    "chat_template_thinking": "chat, thinking",
    "chat_template_no_thinking": "chat, no thinking",
    "agent_tool_loop": "agent",
    "shared_system_prompt": "shared system",
    "branch_conversation": "branches",
}


def load(path: Path, workloads: list[str] | None) -> dict:
    run = json.loads(path.read_text())
    run["records"] = [r for r in run["records"] if not workloads or r["workload"] in workloads]
    if workloads:
        run["records"].sort(key=lambda r: workloads.index(r["workload"]))
    return run


def draw(ax, run: dict, interval: int | None, boundary_block: int | None, max_len: int) -> None:
    records = run["records"]
    for row, record in enumerate(records):
        reused = record["hit"]
        reusable = max(record["ideal"], reused)
        segments = [
            ("reused", 0, reused),
            ("recomputed", reused, reusable - reused),
            ("new", reusable, record["prompt_len"] - reusable),
        ]
        for name, start, width in segments:
            _, color, hatch = SEGMENTS[name]
            ax.broken_barh(
                [(start, width)], (row - 0.4, 0.8), facecolors=color, hatch=hatch, edgecolor="white", linewidth=0
            )
        if interval:
            for position in range(interval, record["prompt_len"], interval):
                ax.plot([position, position], [row - 0.5, row + 0.5], color="black", linestyle="--", linewidth=0.8)
        if boundary_block:
            positions = sorted({b // boundary_block * boundary_block for b in record.get("boundaries", {}).values()})
            ax.plot(positions, [row - 0.4] * len(positions), linestyle="none", **BOUNDARY_MARKER)
        ax.text(
            record["prompt_len"] + max_len * 0.01, row, f"{record['ttft_ms'] / 1000:.1f} s", va="center", fontsize=7
        )
        if row > 0 and records[row - 1]["workload"] != record["workload"]:
            ax.axhline(row - 0.5, color="black", linewidth=0.8)
    computed = sum(r["prompt_len"] - r["hit"] for r in records)
    reused = sum(r["hit"] for r in records)
    ttft = sum(r["ttft_ms"] for r in records) / len(records) / 1000
    ax.set_title(
        f"{run['label']}\nmean time to first token {ttft:.2f} s\n"
        f"prompt tokens computed {computed}, reused from prefix cache {reused}",
        fontsize=10,
    )
    ax.set_xlim(0, max_len * 1.1)
    ax.set_ylim(len(records) - 0.5, -0.5)
    ax.set_xlabel("prompt tokens")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="JSON files written by hybrid_checkpoint_workload.py")
    parser.add_argument("--titles", nargs="*", help="column titles, one per run")
    parser.add_argument(
        "--intervals",
        nargs="*",
        type=int,
        help="INTERVAL mode checkpoint interval in tokens per run, 0 for none; default from the JSON",
    )
    parser.add_argument("--workloads", nargs="*", help="workloads to draw, in this order")
    parser.add_argument(
        "--boundaries",
        nargs="*",
        type=int,
        help="1 to mark the MESSAGE_BOUNDARY save positions of a run, 0 not to, per run; default from the JSON mode",
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    runs = [load(path, args.workloads) for path in args.runs]
    for index, run in enumerate(runs):
        if args.titles:
            run["label"] = args.titles[index]
    max_len = max(r["prompt_len"] for run in runs for r in run["records"])
    num_rows = len(runs[0]["records"])
    figure, axes = plt.subplots(
        1, len(runs), figsize=(7.5 * len(runs), 0.28 * num_rows + 2.2), sharey=True, squeeze=False
    )
    for index, (ax, run) in enumerate(zip(axes[0], runs)):
        interval = args.intervals[index] if args.intervals else run.get("interval")
        marks = args.boundaries[index] if args.boundaries else run.get("mode") == "MESSAGE_BOUNDARY"
        draw(ax, run, interval, KV_BLOCK_SIZE if marks else None, max_len)
    axes[0][0].set_yticks(range(num_rows))
    axes[0][0].set_yticklabels(
        [f"{WORKLOAD_LABELS.get(r['workload'], r['workload'])}, {r['label']}" for r in runs[0]["records"]], fontsize=8
    )
    handles = [
        Patch(facecolor=color, hatch=hatch, edgecolor="white", label=label) for label, color, hatch in SEGMENTS.values()
    ]
    handles.append(
        plt.Line2D([], [], color="black", linestyle="--", linewidth=0.8, label="INTERVAL mode saves the state")
    )
    handles.append(
        plt.Line2D(
            [], [], linestyle="none", label="message boundary: MESSAGE_BOUNDARY saves the state", **BOUNDARY_MARKER
        )
    )
    figure.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(args.output, dpi=100)


if __name__ == "__main__":
    main()
