# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Safe-output job: rerun the failed jobs of the investigated run if the agent proved a transient failure.

Run as ``python3 .github/scripts/ci-doctor/precommit/retry.py`` from the CI Doctor -
Precommit ``retry-precommit`` safe-output job, after the snapshot written by
``prepare.py`` has been downloaded. gh-aw has no built-in rerun safe output, so this
job re-validates the agent request. The diagnosis comment is posted by the built-in
``add-comment`` safe output and the findings are saved by ``tools.repo-memory``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import urllib.error

from api import API, require_env
from pipeline import DATA_DIR, SNAPSHOT_NAME, eligible, resolve_pr


def validate_evidence(item: dict, snapshot: dict) -> dict[int, int]:
    evidence = json.loads(item.get("transient_evidence", "[]"))
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("transient_evidence must be a non-empty array")
    selected = {}
    jobs = {job["id"]: job for job in snapshot["jobs"]}
    for entry in evidence:
        if not isinstance(entry, dict) or set(entry) != {"job_id", "line"}:
            raise ValueError("Each transient evidence entry needs job_id and line only")
        job_id, line = entry["job_id"], entry["line"]
        if type(job_id) is not int or type(line) is not int or job_id not in jobs or job_id in selected:
            raise ValueError("Invalid or duplicate evidence job/line")
        job = jobs[job_id]
        if job["conclusion"] != "failure" or job["aggregate"] or job["log_status"] != "complete":
            raise ValueError("Rerun evidence requires a complete primary failed-job log")
        if not any(hint["line"] == line and hint["transient"] and hint["failed_step"] for hint in job["hints"]):
            raise ValueError("Rerun evidence must match a transient hint in a failed step")
        selected[job_id] = line
    return selected


def announce(outcome: str) -> None:
    """Show the outcome in the log and the job summary; the comment is posted before it is known."""
    print(f"::notice::Automatic retry: {outcome}")
    with open(require_env("GITHUB_STEP_SUMMARY"), "a", encoding="utf-8") as summary:
        summary.write(f"**Automatic retry:** {outcome}\n")


def retry(api: API, event: dict, snapshot: dict, item: dict) -> str:
    """Request a rerun of the failed jobs when every guard passes and return the outcome."""
    if os.environ.get("GH_AW_SAFE_OUTPUTS_STAGED") == "true":
        return "skipped: staged mode"
    event_run = event["workflow_run"]
    if (
        snapshot["repository"] != api.repository
        or snapshot["run_id"] != event_run["id"]
        or snapshot["attempt"] != event_run["run_attempt"]
        or snapshot["head_sha"] != event_run["head_sha"]
    ):
        raise ValueError("Snapshot does not match the triggering run")
    evidence = validate_evidence(item, snapshot)
    run = api.request(f"actions/runs/{snapshot['run_id']}")
    pr = resolve_pr(api, run)
    if not (eligible(run, snapshot["attempt"]) and pr is not None and pr["number"] == snapshot["pr_number"]):
        return "skipped: PR or run changed during investigation"
    if snapshot["attempt"] != 1:
        return "skipped: at most one automatic retry per run"
    if set(evidence) != {job["id"] for job in snapshot["jobs"] if not job["aggregate"]}:
        return "skipped: not all primary failures are proven transient"
    # Recheck immediately before the mutation; the existing rerunner may have acted.
    latest = api.request(f"actions/runs/{run['id']}")
    latest_pr = resolve_pr(api, latest)
    if (
        not eligible(latest, snapshot["attempt"])
        or latest["head_sha"] != snapshot["head_sha"]
        or latest_pr is None
        or latest_pr["number"] != snapshot["pr_number"]
    ):
        return "skipped: another rerunner or a new PR commit superseded this attempt"
    try:
        api.request(f"actions/runs/{run['id']}/rerun-failed-jobs", {}, "POST")
    except urllib.error.HTTPError as error:
        announce(f"failed: GitHub returned HTTP {error.code}")
        raise
    return "requested: failed jobs only (not yet confirmed successful)"


def main() -> None:
    api = API(require_env("GITHUB_REPOSITORY"), require_env("GH_TOKEN"))
    event = json.loads(Path(require_env("GITHUB_EVENT_PATH")).read_text(encoding="utf-8"))
    agent_output = json.loads(Path(require_env("GH_AW_AGENT_OUTPUT")).read_text(encoding="utf-8"))
    items = [item for item in agent_output["items"] if item["type"] == "retry_precommit"]
    if len(items) != 1:
        raise ValueError("Exactly one retry_precommit output is required")
    snapshot = json.loads((DATA_DIR / SNAPSHOT_NAME).read_text(encoding="utf-8"))
    announce(retry(api, event, snapshot, items[0]))


if __name__ == "__main__":
    main()
