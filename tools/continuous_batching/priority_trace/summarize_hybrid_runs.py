# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Compares runs of hybrid_checkpoint_workload.py: one row per run in a markdown table and one figure.

The figure has three panels: the mean time to first token per agent step (requests labeled "... step N"), the prompt
tokens computed and reused, and the device cache size next to the bytes the offload store wrote and read back.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MIB = 1024 * 1024


def load(path: Path, workloads: list[str] | None) -> dict:
    run = json.loads(path.read_text())
    run["records"] = [r for r in run["records"] if not workloads or r["workload"] in workloads]
    stats = [s for name, s in run.get("workload_stats", {}).items() if not workloads or name in workloads]
    run["totals"] = {
        "wall_s": sum(s["wall_s"] for s in stats),
        "max_cache_size_in_bytes": max((s["max_cache_size_in_bytes"] for s in stats), default=0),
        **{
            key: sum(s[key] for s in stats)
            for key in (
                "offload_kv_blocks_stored",
                "offload_kv_blocks_loaded",
                "offload_la_blocks_stored",
                "offload_la_blocks_loaded",
                "offload_blocks_dropped",
            )
        },
    }
    return run


def summarize(run: dict, kv_block_bytes: int, la_block_bytes: int) -> dict:
    records = run["records"]
    t = run["totals"]
    return {
        "label": run["label"],
        "computed": sum(r["prompt_len"] - r["hit"] for r in records),
        "reused": sum(r["hit"] for r in records),
        "ideal": sum(r["ideal"] for r in records),
        "ttft_s": sum(r["ttft_ms"] for r in records) / len(records) / 1000,
        "wall_s": t["wall_s"],
        "device_mib": t["max_cache_size_in_bytes"] / MIB,
        "stored_mib": (t["offload_kv_blocks_stored"] * kv_block_bytes + t["offload_la_blocks_stored"] * la_block_bytes)
        / MIB,
        "loaded_mib": (t["offload_kv_blocks_loaded"] * kv_block_bytes + t["offload_la_blocks_loaded"] * la_block_bytes)
        / MIB,
        "stores": f"{t['offload_kv_blocks_stored']} / {t['offload_la_blocks_stored']}",
        "loads": f"{t['offload_kv_blocks_loaded']} / {t['offload_la_blocks_loaded']}",
        "dropped": t["offload_blocks_dropped"],
    }


def ttft_per_step(run: dict) -> dict[int, float]:
    steps: dict[int, list[float]] = {}
    for record in run["records"]:
        match = re.search(r"step (\d+)$", record["label"])
        if match:
            steps.setdefault(int(match.group(1)), []).append(record["ttft_ms"] / 1000)
    return {step: sum(values) / len(values) for step, values in sorted(steps.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="JSON files written by hybrid_checkpoint_workload.py")
    parser.add_argument("--titles", nargs="*", help="run names, one per run; default the labels in the JSON")
    parser.add_argument("--workloads", nargs="*", help="workloads to count")
    parser.add_argument("--kv-block-bytes", type=int, default=598016, help="bytes of one KV block (Qwen3.5-4B, CPU)")
    parser.add_argument(
        "--la-block-bytes", type=int, default=53477376, help="bytes of one linear-attention state (Qwen3.5-4B, CPU)"
    )
    parser.add_argument("--title", default="", help="figure title")
    parser.add_argument("-o", "--output", type=Path, help="figure to write")
    args = parser.parse_args()

    runs = [load(path, args.workloads) for path in args.runs]
    for index, run in enumerate(runs):
        if args.titles:
            run["label"] = args.titles[index]
    rows = [summarize(run, args.kv_block_bytes, args.la_block_bytes) for run in runs]

    print(
        "| Config | Prompt tokens computed | Reused (of ideal) | Mean TTFT | Wall | Device cache | "
        "Store writes KV / LA | Store reads KV / LA | Written | Read |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['label']} | {row['computed']} | {row['reused']} ({100 * row['reused'] / max(row['ideal'], 1):.0f}%)"
            f" | {row['ttft_s']:.2f} s | {row['wall_s']:.0f} s | {row['device_mib']:.0f} MiB | {row['stores']}"
            f" | {row['loads']} | {row['stored_mib']:.0f} MiB | {row['loaded_mib']:.0f} MiB |"
        )

    if args.output is None:
        return
    figure, (ax_ttft, ax_tokens, ax_memory) = plt.subplots(1, 3, figsize=(18, 5.5))
    labels = [row["label"] for row in rows]
    positions = range(len(rows))

    all_steps: set[int] = set()
    for run in runs:
        steps = ttft_per_step(run)
        all_steps.update(steps)
        if steps:
            ax_ttft.plot(list(steps), list(steps.values()), marker="o", label=run["label"])
    ax_ttft.set_xticks(sorted(all_steps))
    ax_ttft.set_xlabel("agent step")
    ax_ttft.set_ylabel("mean time to first token, s")
    ax_ttft.set_title("Time to first token per agent step")
    ax_ttft.set_ylim(bottom=0)
    ax_ttft.legend(fontsize=8)

    ax_tokens.barh(positions, [row["reused"] for row in rows], color="#2ca02c", label="reused from prefix cache")
    ax_tokens.barh(
        positions,
        [row["computed"] for row in rows],
        left=[row["reused"] for row in rows],
        color="#1f77b4",
        label="computed",
    )
    for position, row in zip(positions, rows):
        ax_tokens.text(row["reused"] + row["computed"], position, f" {row['wall_s']:.0f} s", va="center", fontsize=8)
    ax_tokens.set_yticks(list(positions), labels, fontsize=8)
    ax_tokens.invert_yaxis()
    ax_tokens.set_xlabel("prompt tokens (wall time after the bar)")
    ax_tokens.set_title("Prompt tokens")
    ax_tokens.legend(fontsize=8, loc="lower right")

    height = 0.27
    ax_memory.barh(
        [p - height for p in positions],
        [row["device_mib"] for row in rows],
        height,
        color="#7f7f7f",
        label="device cache",
    )
    ax_memory.barh(positions, [row["stored_mib"] for row in rows], height, color="#9467bd", label="written to store")
    ax_memory.barh(
        [p + height for p in positions], [row["loaded_mib"] for row in rows], height, color="#ff7f0e", label="read back"
    )
    ax_memory.set_yticks(list(positions), labels, fontsize=8)
    ax_memory.invert_yaxis()
    ax_memory.set_xlabel("MiB")
    ax_memory.set_title("Device cache and offload store traffic")
    ax_memory.legend(fontsize=8, loc="lower right")

    if args.title:
        figure.suptitle(args.title)
    figure.tight_layout()
    figure.savefig(args.output, dpi=100)


if __name__ == "__main__":
    main()
