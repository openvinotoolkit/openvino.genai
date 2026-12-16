# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Render the continuous-batching scheduler trace written when OV_GENAI_SCHEDULER_TRACE is set.

Each trace line describes one pipeline step: per request, its priority, state, processed/scheduled/generated
tokens, prompt tokens reused from the prefix cache and KV blocks. Pass several traces to compare them side by
side on one time axis, for example the default (<prefix>.0.jsonl) and the priority (<prefix>.1.jsonl) runs of
priority_serving_scenario, and the prefix-sharing runs of its fanout workload (<prefix>.2.jsonl with priority
scheduling, <prefix>.3.jsonl without). When
<prefix>.results.json exists, requests are labelled by session (for example "chat-3 turn 1" or
"agent-1.2 turn 1").

    OV_GENAI_SCHEDULER_TRACE=/tmp/run ./priority_serving_scenario <MODEL_DIR> KEEP_IF_POSSIBLE demo
    python visualize_scheduler_trace.py /tmp/run.0.jsonl /tmp/run.1.jsonl --titles default priority -o run.png

    OV_GENAI_SCHEDULER_TRACE=/tmp/fan ./priority_serving_scenario <MODEL_DIR> KEEP_IF_POSSIBLE fanout
    python visualize_scheduler_trace.py /tmp/fan.0.jsonl /tmp/fan.1.jsonl /tmp/fan.2.jsonl \
        --titles default priority "priority + prefix sharing" -o fanout.png

Requests that wait while another request computes their shared prompt prefix (share_in_flight_prefix) are
drawn as "waiting for in-flight prefix"; titles also show how many prompt tokens were computed and how many were
reused from the prefix cache.

Panels: requests over time, tokens computed per step by priority, step duration, and with --kv the KV cache
blocks in use by priority.

With --retention (GenerationConfig::cache_retention, the "retention" workload of priority_serving_scenario), rows
show each request's retention hint and the prompt tokens it reused from the prefix cache, titles show how much of
the resumed turns' prompts was reused, and the KV panel adds the cached blocks that no request uses, by retention
priority: the order in which the cache overwrites them.

    OV_GENAI_SCHEDULER_TRACE=/tmp/ret ./priority_serving_scenario <MODEL_DIR> KEEP_IF_POSSIBLE retention
    python visualize_scheduler_trace.py /tmp/ret.0.jsonl /tmp/ret.1.jsonl \
        --titles "LRU" "LRU + retention hints" --kv --retention -o retention.png

With --offload (runs with SchedulerConfig::cache_offload, PRIORITY_SERVING_OFFLOAD_DIR of priority_serving_scenario),
rows show the prompt tokens a request read back from the offload store, titles split the reused prompt tokens into
device memory and store, and a panel shows the KV blocks written to the store, read back from it and dropped
because no staging buffer was free, accumulated over the run.

    OV_GENAI_SCHEDULER_TRACE=/tmp/mem PRIORITY_SERVING_OFFLOAD_DIR=/tmp/store \
        ./priority_serving_scenario <MODEL_DIR> KEEP_IF_POSSIBLE pressure
    python visualize_scheduler_trace.py /tmp/mem.1.jsonl /tmp/mem.3.jsonl \
        --titles priority "priority + offload" --kv --offload -o pressure_offload.png
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


# Trace state -> (legend label, color), in legend order.
STATES = {
    "waiting": ("queued: step budget is full", "#c7c7c7"),
    "prefill": ("processing prompt", "#1f77b4"),
    "decode": ("generating answer", "#2ca02c"),
    "throttled": ("held back for higher priority", "#f2c14e"),
    "in_flight_prefix_wait": ("waiting for in-flight prefix", "#9467bd"),
    "preempted": ("evicted: KV cache released", "#d62728"),
    "store_read_wait": ("reading evicted KV back from store", "#17becf"),
    "recompute": ("rebuilding evicted KV cache", "#ff7f0e"),
}
PRIORITY_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
# Offload counter of a step -> (legend label, color, line style), accumulated over the run.
OFFLOAD_SERIES = [
    ("stored", "written to store", "#8c564b", "-"),
    ("loaded", "read back from store", "#17becf", "-"),
    ("dropped", "dropped: no staging buffer", "#d62728", "--"),
]
# Cached blocks by retention priority -> (legend label, color), in the order eviction takes them.
RETENTION_CLASSES = [
    ("cached, evicted first (retention < 0)", "#f4a3a3", lambda priority: priority < 0),
    ("cached, no hint (retention 0)", "#d9d9d9", lambda priority: priority == 0),
    ("cached, kept (retention > 0)", "#8fd18f", lambda priority: priority > 0),
]


def load_trace(path):
    with open(path, encoding="utf-8") as trace_file:
        return [json.loads(line) for line in trace_file if line.strip()]


def load_request_names(trace_path):
    """Maps request id -> "session turn N" from <prefix>.results.json written by priority_serving_scenario."""
    match = re.fullmatch(r"(.*)\.(\d+)\.jsonl", str(trace_path))
    if not match:
        return {}
    results_path = Path(match.group(1) + ".results.json")
    if not results_path.exists():
        return {}
    runs = json.loads(results_path.read_text(encoding="utf-8"))
    run_index = int(match.group(2))
    if run_index >= len(runs):
        return {}
    return {r["request_id"]: (r["session"], r["turn"]) for r in runs[run_index]}


def x_values(steps, axis):
    return [step["time_ms"] / 1000.0 if axis == "time" else step["step"] for step in steps]


def collect_requests(steps):
    """Returns {request_id: {"priority": int, "rows": [(step_index, request_record)]}} in submission order."""
    requests = {}
    for step_index, step in enumerate(steps):
        for record in step["requests"]:
            entry = requests.setdefault(record["id"], {"priority": record["priority"], "rows": []})
            entry["rows"].append((step_index, record))
    return requests


def first_token_index(entry):
    # Tokens sampled in a step are visible in the trace of the next step.
    return next((i for i, r in entry["rows"] if r["generated"] > 0), None)


def priority_names(requests, names):
    """Maps priority -> legend name, for example "chat (priority 1)" when every request of it is a chat."""
    kinds = defaultdict(set)
    for request_id, entry in requests.items():
        if request_id in names:
            kinds[entry["priority"]].add(names[request_id][0].split("-")[0])
    return {
        p: (f"{kinds[p].pop()} (priority {p})" if len(kinds[p]) == 1 else f"priority {p}")
        for p in {e["priority"] for e in requests.values()}
    }


def summarize(steps, requests, names, axis):
    xs = x_values(steps, axis)
    unit = "s" if axis == "time" else "steps"
    print(
        f"{'request':>16} {'priority':>8} {'arrival':>8} {'first token after':>18} {'answer after':>13} "
        f"{'held-back steps':>16} {'evicted steps':>14} {'rebuild steps':>14} {'in-flight prefix wait steps':>28} "
        f"{'reused tokens':>14} {'from store':>11}  [{unit}]"
    )
    for request_id, entry in requests.items():
        rows = entry["rows"]
        arrive = xs[rows[0][0]]
        first = first_token_index(entry)
        last_index = rows[-1][0]
        finish = xs[last_index + 1] if last_index + 1 < len(xs) else xs[last_index]
        counts = defaultdict(int)
        for _, record in rows:
            counts[record["state"]] += 1
        ttft = f"{xs[first] - arrive:18.2f}" if first is not None else f"{'-':>18}"
        name = f"{names[request_id][0]}, turn {names[request_id][1] + 1}" if request_id in names else f"#{request_id}"
        print(
            f"{name:>16} {entry['priority']:>8} {arrive:>8.2f} {ttft} {finish - arrive:13.2f} "
            f"{counts['throttled']:>16} {counts['preempted']:>14} {counts['recompute']:>14} "
            f"{counts['in_flight_prefix_wait']:>28} {rows[-1][1].get('cached', 0):>14} "
            f"{rows[-1][1].get('offload_hit', 0):>11}"
        )


def mean_first_token_delay(steps, requests, priority, axis):
    xs = x_values(steps, axis)
    delays = [
        xs[first] - xs[e["rows"][0][0]]
        for e in requests.values()
        if e["priority"] == priority and (first := first_token_index(e)) is not None
    ]
    return statistics.mean(delays) if delays else None


def prompt_token_totals(steps, requests):
    """Returns (prompt tokens computed, prompt tokens reused from the prefix cache), or None for old traces."""
    if "cached" not in steps[0]["requests"][0]:
        return None
    computed = sum(
        min(r["scheduled"], max(r["prompt_len"] - r["processed"], 0)) for step in steps for r in step["requests"]
    )
    reused = sum(entry["rows"][-1][1]["cached"] for entry in requests.values())
    return computed, reused


def offload_hit_tokens(requests):
    """Returns the prompt tokens that requests read back from the offload store."""
    return sum(entry["rows"][-1][1].get("offload_hit", 0) for entry in requests.values())


def retention_tag(retention):
    """Short label of a request's retention hint, for example "keep 10 for 16 s" or "evict first"."""
    if not retention:
        return ""
    if retention["priority"] < 0:
        return "evict first"
    ttl = f" for {retention['ttl_ms'] / 1000:g} s" if retention.get("ttl_ms") is not None else ""
    return f"keep {retention['priority']}{ttl}"


def resumed_turn_reuse(steps, requests, names, axis):
    """Returns (reused prompt tokens, prompt tokens, mean time to first token) of turns after the first."""
    xs = x_values(steps, axis)
    reused = total = 0
    delays = []
    for request_id, entry in requests.items():
        if request_id not in names or names[request_id][1] == 0:
            continue
        last = entry["rows"][-1][1]
        reused += last["cached"]
        total += last["prompt_len"]
        first = first_token_index(entry)
        if first is not None:
            delays.append(xs[first] - xs[entry["rows"][0][0]])
    if total == 0:
        return None
    return reused, total, statistics.mean(delays) if delays else None


def ordered_requests(requests):
    """Highest priority first, submission order within a priority."""
    return sorted(requests.items(), key=lambda item: -item[1]["priority"])


def plot_timeline(ax, steps, requests, names, axis, retention=False, offload=False):
    xs = x_values(steps, axis)
    widths = [xs[i + 1] - xs[i] if i + 1 < len(xs) else (xs[i] - xs[i - 1] if i else 1) for i in range(len(xs))]
    labels, previous_priority = [], None
    for row, (request_id, entry) in enumerate(ordered_requests(requests)):
        if previous_priority is not None and entry["priority"] != previous_priority:
            ax.axhline(row - 0.5, color="black", linewidth=0.8)
        previous_priority = entry["priority"]
        segments = defaultdict(list)
        for step_index, record in entry["rows"]:
            segments[record["state"]].append((xs[step_index], widths[step_index]))
        for state, bars in segments.items():
            ax.broken_barh(bars, (row - 0.4, 0.8), facecolors=STATES.get(state, (state, "black"))[1])
        first = first_token_index(entry)
        if first is not None:
            ax.plot(xs[first], row, marker="o", color="black", markersize=3)
        name = names.get(request_id)
        label = f"{name[0]}, turn {name[1] + 1}" if name else f"#{request_id} p{entry['priority']}"
        offload_hit = entry["rows"][-1][1].get("offload_hit", 0) if offload else 0
        resumed = bool(name and name[1] > 0)
        if retention:
            last = entry["rows"][-1][1]
            tag = retention_tag(last.get("retention"))
            if tag:
                end = xs[entry["rows"][-1][0]] + widths[entry["rows"][-1][0]]
                ax.annotate(
                    tag,
                    (end, row),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize="x-small",
                    color="#2c7a2c" if not tag.startswith("evict") else "#b22222",
                )
            if name and name[1] > 0:
                start = xs[entry["rows"][0][0]]
                ax.annotate(
                    f"reused {last['cached']}/{last['prompt_len']}" + (f", store {offload_hit}" if offload_hit else ""),
                    (start, row),
                    xytext=(-4, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize="x-small",
                )
        if offload_hit and not (retention and resumed):
            ax.annotate(
                f"from store {offload_hit}",
                (xs[entry["rows"][0][0]], row),
                xytext=(-4, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize="x-small",
                color="#0f8a96",
            )
        labels.append(label)
    ax.set_yticks(range(len(labels)), labels, fontsize="small")
    ax.set_ylim(len(labels) - 0.5, -0.5)


def plot_scheduled_tokens(ax, steps, requests, names, axis, show_legend):
    xs = x_values(steps, axis)
    labels = priority_names(requests, names)
    priorities = sorted(labels, reverse=True)
    series = [
        [sum(r["scheduled"] for r in step["requests"] if r["priority"] == p) for step in steps] for p in priorities
    ]
    ax.stackplot(
        xs,
        series,
        labels=[labels[p] for p in priorities],
        step="post",
        colors=[PRIORITY_COLORS[i % len(PRIORITY_COLORS)] for i in range(len(priorities))],
    )
    ax.set_ylabel("tokens computed\nper step")
    if show_legend:
        ax.legend(loc="upper right", fontsize="small")


def plot_step_duration(ax, steps, axis):
    if "step_ms" not in steps[0]:
        ax.set_visible(False)
        return
    ax.step(x_values(steps, axis), [step.get("step_ms", 0) for step in steps], where="post", color="black")
    ax.set_ylabel("step duration,\nms")
    ax.set_ylim(bottom=0)


def plot_kv_blocks(ax, steps, requests, names, axis, show_legend, retention=False):
    """KV blocks held only by requests of each priority, plus blocks shared by several requests (prefix caching).
    With retention, also the cached blocks that no request uses, by retention priority."""
    xs = x_values(steps, axis)
    labels = priority_names(requests, names)
    priorities = sorted(labels, reverse=True)
    private_key = "kv_private_blocks" if "kv_private_blocks" in steps[0]["requests"][0] else "kv_blocks"
    series = [
        [sum(r[private_key] for r in step["requests"] if r["priority"] == p) for step in steps] for p in priorities
    ]
    series_labels = [labels[p] for p in priorities]
    colors = [PRIORITY_COLORS[i % len(PRIORITY_COLORS)] for i in range(len(priorities))]
    if "shared_kv_blocks" in steps[0]:
        series.append([step["shared_kv_blocks"] for step in steps])
        series_labels.append("shared prefix")
        colors.append("dimgray")
    if retention and "cached_kv_blocks" in steps[0]:
        for label, color, matches in RETENTION_CLASSES:
            series.append(
                [
                    sum(count for priority, count in step["cached_kv_blocks"].items() if matches(int(priority)))
                    for step in steps
                ]
            )
            series_labels.append(label)
            colors.append(color)
    ax.stackplot(xs, series, labels=series_labels, colors=colors, step="post", alpha=0.85)
    y_max = max(max((sum(values) for values in zip(*series)), default=0), 1) * 1.3
    capacity = max(step["total_kv_blocks"] for step in steps)
    if capacity <= y_max:
        ax.axhline(capacity, color="black", linestyle="--", label="capacity")
        y_max = max(y_max, capacity * 1.1)
    ax.set_ylim(0, y_max)
    ax.set_ylabel("KV cache\nblocks" if retention else "KV cache\nblocks in use")
    # With retention the legend is long; main() draws it below the figure.
    if show_legend and not retention:
        ax.legend(loc="upper right", fontsize="small")


def plot_offload(ax, steps, axis, show_legend):
    """KV blocks written to the offload store, read back from it and dropped, accumulated over the run.
    Returns the largest total; the row shares its y axis, so main() sets the limit once for all runs."""
    ax.set_ylabel("offload\nKV blocks")
    if "offload" not in steps[0]:
        ax.text(0.5, 0.5, "offload off", transform=ax.transAxes, ha="center", va="center", color="gray")
        return 0
    xs = x_values(steps, axis)
    largest = 0
    for key, label, color, style in OFFLOAD_SERIES:
        total, series = 0, []
        for step in steps:
            total += step["offload"]["kv"][key]
            series.append(total)
        if key == "dropped" and total == 0:
            continue
        ax.step(xs, series, where="post", color=color, linestyle=style, label=label)
        largest = max(largest, total)
    if show_legend:
        ax.legend(loc="upper left", fontsize="small")
    return largest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path, help="Trace files written by the pipeline")
    parser.add_argument("--titles", nargs="+", help="Title per trace")
    parser.add_argument("--x-axis", choices=["step", "time"], default="time")
    parser.add_argument("--kv", action="store_true", help="Add the KV cache panel")
    parser.add_argument(
        "--retention",
        action="store_true",
        help="Show retention hints, reused prompt tokens of resumed turns and cached blocks by retention priority",
    )
    parser.add_argument(
        "--offload",
        action="store_true",
        help="Show prompt tokens read back from the offload store and add the offload panel",
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("scheduler_trace.png"))
    args = parser.parse_args()

    titles = args.titles or [path.name for path in args.traces]
    if len(titles) != len(args.traces):
        parser.error(f"--titles expects {len(args.traces)} values, got {len(titles)}")
    traces = [(load_trace(path), load_request_names(path)) for path in args.traces]
    num_requests = max(len(collect_requests(steps)) for steps, _ in traces)
    panel_heights = [max(3.0, 0.22 * num_requests), 1.6, 1.2] + ([2.2 if args.retention else 1.6] if args.kv else [])
    if args.offload:
        panel_heights.append(1.4)
    figure, axes = plt.subplots(
        len(panel_heights),
        len(traces),
        figsize=(7.5 * len(traces), sum(panel_heights) + 1.5 + (0.7 if args.kv and args.retention else 0)),
        squeeze=False,
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": panel_heights},
    )
    present_states = set()
    # The offload legend goes to the first run with offload.
    first_offload_column = next((i for i, (steps, _) in enumerate(traces) if "offload" in steps[0]), 0)
    offload_max = 0
    for column, ((steps, names), title, path) in enumerate(zip(traces, titles, args.traces)):
        requests = collect_requests(steps)
        present_states |= {record["state"] for entry in requests.values() for _, record in entry["rows"]}
        print(f"== {title} ({path})")
        summarize(steps, requests, names, args.x_axis)
        top = max(entry["priority"] for entry in requests.values())
        delay = mean_first_token_delay(steps, requests, top, args.x_axis)
        unit = "s" if args.x_axis == "time" else "steps"
        subtitle = (
            f"\n{priority_names(requests, names)[top].split(' (')[0]}: mean time to first token {delay:.2f} {unit}"
            if delay is not None and len({e["priority"] for e in requests.values()}) > 1
            else ""
        )
        totals = prompt_token_totals(steps, requests)
        if totals is not None:
            subtitle += f"\nprompt tokens computed {totals[0]}, reused from prefix cache {totals[1]}"
            if args.offload and "offload" in steps[0]:
                subtitle += f" (from store {offload_hit_tokens(requests)})"
        resumed = resumed_turn_reuse(steps, requests, names, args.x_axis) if args.retention else None
        if resumed is not None:
            reused, total, delay = resumed
            subtitle += f"\nresumed turns: {100 * reused / total:.0f}% of prompt reused"
            if delay is not None:
                subtitle += f", first token after {delay:.2f} {unit}"
        axes[0][column].set_title(title + subtitle)
        plot_timeline(axes[0][column], steps, requests, names, args.x_axis, args.retention, args.offload)
        plot_scheduled_tokens(axes[1][column], steps, requests, names, args.x_axis, column == 0)
        plot_step_duration(axes[2][column], steps, args.x_axis)
        if args.kv:
            plot_kv_blocks(axes[3][column], steps, requests, names, args.x_axis, column == 0, args.retention)
        if args.offload:
            offload_max = max(
                offload_max, plot_offload(axes[-1][column], steps, args.x_axis, column == first_offload_column)
            )
        axes[-1][column].set_xlabel("time since start, s" if args.x_axis == "time" else "scheduler step")
    if args.offload:
        axes[-1][0].set_ylim(0, max(offload_max, 1) * 1.15)
    handles = [Patch(color=color, label=label) for state, (label, color) in STATES.items() if state in present_states]
    handles.append(Line2D([], [], marker="o", color="black", linestyle="", markersize=4, label="first token"))
    figure.legend(handles=handles, loc="upper center", ncols=len(handles), fontsize="small", frameon=False)
    bottom = 0.0
    if args.kv and args.retention:
        kv_handles, kv_labels = axes[3][0].get_legend_handles_labels()
        figure.legend(kv_handles, kv_labels, loc="lower center", ncols=4, fontsize="small", frameon=False)
        bottom = 0.7 / figure.get_figheight()
    figure.tight_layout(rect=(0, bottom, 1, 1 - 0.45 / figure.get_figheight()))
    figure.savefig(args.output, dpi=120)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
