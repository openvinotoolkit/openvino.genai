# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pre-agent job: download failed-job logs, extract hints and write the evidence snapshot.

Run as ``python3 .github/scripts/ci-doctor/precommit/prepare.py`` from the CI Doctor -
Precommit ``prepare`` job. Writes ``should_investigate``, ``failure_summary``
and ``needed_effort`` to ``GITHUB_OUTPUT``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import urllib.error

from api import API, require_env
from logs import hints, redact_log, routing_summary, signature
from pipeline import DATA_DIR, SNAPSHOT_NAME, comment_header, eligible, find_comment, memory_record_path, resolve_pr

MAX_JOBS = 12


def output(**values: Any) -> None:
    with open(require_env("GITHUB_OUTPUT"), "a", encoding="utf-8") as handle:
        for key, value in values.items():
            text = str(value)
            if "\n" in text or "\r" in text:
                raise ValueError("Job outputs must be single-line")
            handle.write(f"{key}={text}\n")


def prepare(api: API, event: dict, directory: Path) -> None:
    event_run = event["workflow_run"]
    run = api.request(f"actions/runs/{int(event_run['id'])}")
    output(should_investigate="false")
    if not eligible(run, event_run["run_attempt"]):
        print("Skipping unsupported, superseded, or non-failed PR run")
        return
    pr = resolve_pr(api, run)
    if pr is None:
        return
    if find_comment(api, pr["number"], run["id"], run["run_attempt"]) is not None:
        print("This run attempt has already been investigated")
        return
    all_jobs = api.pages(f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs", "jobs")
    overall_status = [
        job for job in all_jobs if job["name"].startswith("ci/gha_overall_status")
    ]
    if not any(job["conclusion"] == "failure" for job in overall_status):
        print("Required ci/gha_overall_status job did not fail; skipping optional failures")
        return
    failures = [job for job in all_jobs if job["conclusion"] in ("failure", "timed_out", "cancelled")]
    if not failures:
        print("No failed jobs to investigate")
        return
    # Primary failures first; aggregate status jobs carry little diagnostic information.
    failures.sort(key=lambda job: job["name"].startswith("ci/gha_overall_status"))
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    downloaded_jobs = 0
    for job in failures:
        aggregate = job["name"].startswith("ci/gha_overall_status")
        entry = {
            "id": job["id"],
            "name": job["name"],
            "conclusion": job["conclusion"],
            "aggregate": aggregate,
            "failed_steps": [step["name"] for step in job["steps"] if step["conclusion"] == "failure"],
            "log_status": "aggregate status; no log needed" if aggregate else "omitted: job budget",
            "hints": [],
        }
        if not aggregate and downloaded_jobs < MAX_JOBS:
            downloaded_jobs += 1
            try:
                text, truncated = api.log(job["id"])
                text = redact_log(text)
                (directory / f"job-{job['id']}.log").write_text(text, encoding="utf-8")
                entry["log_status"] = "truncated" if truncated else "complete"
                entry["hints"] = hints(text, job["steps"])
            except urllib.error.HTTPError as error:
                if error.code not in (404, 410):
                    raise
                entry["log_status"] = f"unavailable: HTTP {error.code}"
                print(f"::warning::Job {job['id']} log unavailable: HTTP {error.code}")
        entry["signature"] = signature(entry)
        jobs.append(entry)
    groups = len({job["signature"] for job in jobs if not job["aggregate"]})
    incomplete = sum(
        job["log_status"] != "complete" for job in jobs if not job["aggregate"]
    )
    effort = "low" if groups == 1 and not incomplete else "medium" if groups <= 3 and not incomplete else "high"
    snapshot = {
        "repository": api.repository,
        "run_id": run["id"],
        "attempt": run["run_attempt"],
        "workflow": run["name"],
        "head_sha": run["head_sha"],
        "pr_number": pr["number"],
        "memory_file": memory_record_path(run["id"], run["run_attempt"]),
        "comment_header": comment_header(
            api.repository, run["id"], run["run_attempt"], run["name"], run["head_sha"]
        ),
        "jobs": jobs,
        "needed_effort": effort,
    }
    (directory / SNAPSHOT_NAME).write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    output(
        should_investigate="true",
        failure_summary=routing_summary(jobs),
        needed_effort=f"{effort}; failed_jobs={len(jobs)}; signatures={groups}; incomplete_logs={incomplete}",
    )


def main() -> None:
    api = API(require_env("GITHUB_REPOSITORY"), require_env("GH_TOKEN"))
    event = json.loads(Path(require_env("GITHUB_EVENT_PATH")).read_text(encoding="utf-8"))
    prepare(api, event, DATA_DIR)


if __name__ == "__main__":
    main()
