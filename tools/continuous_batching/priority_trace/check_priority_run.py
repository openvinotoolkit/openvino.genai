# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Check a priority_serving_scenario run against its default-scheduler run.

Greedy outputs of the two runs can differ without a bug: priority scheduling changes which requests share a
step and how prompts are split into chunks, which changes floating-point rounding and can flip a near-tie
token. The rules below therefore fail only on patterns that rounding does not produce:

1. Every request finishes in both runs.
2. No output of either run is one token repeated, the typical result of reading wrong KV or logits. This
   rule also covers the default run, which is the reference for the other rules.
3. At most half of the requests differ from the default run at their first token. Rounding flips a few;
   a scheduling bug that mixes up requests or positions breaks nearly all of them.
4. A request whose KV cache was reclaimed and rebuilt produces the same first token after the rebuild as the
   default run, whenever its earlier tokens matched. A rebuild bug (wrong positions, missing or duplicated
   tokens) breaks exactly that token.

Other differences are reported, not failed.

    OV_GENAI_SCHEDULER_TRACE=/tmp/run ./priority_serving_scenario <MODEL_DIR> KEEP_IF_POSSIBLE pressure
    python check_priority_run.py /tmp/run
"""

import argparse
import json
import sys


def load_trace(path):
    with open(path, encoding="utf-8") as trace_file:
        return [json.loads(line) for line in trace_file if line.strip()]


def rebuild_points(steps):
    """Returns {request_id: [generated tokens when its KV was reclaimed, ...]} from the trace states."""
    points = {}
    previous_state = {}
    for step in steps:
        for record in step["requests"]:
            lost = record["state"] in ("preempted", "recompute")
            if lost and previous_state.get(record["id"]) not in ("preempted", "recompute"):
                points.setdefault(record["id"], []).append(record["generated"])
            previous_state[record["id"]] = record["state"]
    return points


def common_prefix(a, b):
    length = 0
    while length < min(len(a), len(b)) and a[length] == b[length]:
        length += 1
    return length


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefix", help="OV_GENAI_SCHEDULER_TRACE value used for the run")
    args = parser.parse_args()

    with open(f"{args.prefix}.results.json", encoding="utf-8") as results_file:
        default_run, priority_run = json.load(results_file)
    default_turns = {(t["session"], t["turn"]): t for t in default_run}
    priority_turns = {(t["session"], t["turn"]): t for t in priority_run}
    failures = []

    # Rule 1: every request finishes in both runs.
    for name, turns in (("default", default_turns), ("priority", priority_turns)):
        for key, turn in turns.items():
            if not turn["finished"]:
                failures.append(f"rule 1: {key[0]} turn {key[1]} did not finish in the {name} run")
    if default_turns.keys() != priority_turns.keys():
        failures.append(
            f"rule 1: the runs completed different turns: {sorted(default_turns.keys() ^ priority_turns.keys())}"
        )

    # Rule 2: no output is one token repeated.
    min_degenerate_length = 4
    for name, turns in (("default", default_turns), ("priority", priority_turns)):
        for key, turn in sorted(turns.items()):
            ids = turn["generated_ids"]
            if len(ids) >= min_degenerate_length and len(set(ids)) == 1:
                failures.append(
                    f"rule 2: {key[0]} turn {key[1]} in the {name} run repeats token {ids[0]} {len(ids)} times"
                )

    # Rule 3: at most half of the requests differ at their first token.
    pairs = [
        (key, default_turns[key]["generated_ids"], priority_turns[key]["generated_ids"])
        for key in sorted(default_turns.keys() & priority_turns.keys())
    ]
    compared = [(key, a, b) for key, a, b in pairs if a and b]
    first_token_differs = [key for key, a, b in compared if a[0] != b[0]]
    if len(first_token_differs) * 2 > len(compared):
        failures.append(f"rule 3: {len(first_token_differs)} of {len(compared)} requests differ at the first token")

    # Rule 4: the first token after each rebuild matches whenever the earlier tokens matched.
    points = rebuild_points(load_trace(f"{args.prefix}.1.jsonl"))
    num_rebuilds_checked = 0
    for key, a, b in pairs:
        shared = common_prefix(a, b)
        for generated in points.get(priority_turns[key]["request_id"], []):
            if generated >= min(len(a), len(b)) or shared < generated:
                continue  # nothing generated after the rebuild, or the outputs already differed before it
            num_rebuilds_checked += 1
            if a[generated] != b[generated]:
                failures.append(
                    f"rule 4: {key[0]} turn {key[1]} differs at the first token after its rebuild (token {generated})"
                )

    print(f"Compared {len(pairs)} requests; {num_rebuilds_checked} rebuilds checked.")
    for key, a, b in pairs:
        if a != b:
            print(f"  difference: {key[0]} turn {key[1]} after {common_prefix(a, b)} tokens")
    for failure in failures:
        print(f"FAILED {failure}")
    print("Checks: " + ("FAILED" if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
