# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Triggering-run checks and the evidence handoff shared by the prepare and retry jobs."""

from __future__ import annotations

from pathlib import Path
import re
import urllib.parse

from api import API

WORKFLOWS = {
    "Linux (Ubuntu 22.04, Python 3.11)": ".github/workflows/linux.yml",
    "macOS (15, Python 3.11)": ".github/workflows/mac.yml",
    "Manylinux 2_28": ".github/workflows/manylinux_2_28.yml",
    "Windows (VS 2022, Python 3.11)": ".github/workflows/windows.yml",
}
# Uploaded by prepare.py and downloaded into the agent and retry jobs.
DATA_DIR = Path("/tmp/gh-aw/agent/ci-doctor-precommit")
SNAPSHOT_NAME = "snapshot.json"


def eligible(run: dict, attempt: int) -> bool:
    return (
        run["name"] in WORKFLOWS
        and run["path"] == WORKFLOWS[run["name"]]
        and run["event"] == "pull_request"
        and run["status"] == "completed"
        and run["conclusion"] in ("failure", "timed_out")
        and run["run_attempt"] == attempt
    )


def resolve_pr(api: API, run: dict) -> dict | None:
    candidates = run["pull_requests"]
    head_repository = run.get("head_repository")
    if not head_repository or not run.get("head_branch"):
        print(f"Run {run['id']} has no resolvable head repository/branch")
        return None
    if not candidates:
        # Workflow-run records often omit PR associations, especially for forked heads.
        query = urllib.parse.urlencode(
            {"state": "open", "head": f"{head_repository['full_name']}:{run['head_branch']}"}
        )
        candidates = api.pages(f"pulls?{query}")
    matches = []
    for candidate in candidates:
        pr = api.request(f"pulls/{candidate['number']}")
        if (
            pr["state"] == "open"
            and pr["base"]["repo"]["full_name"] == api.repository
            and pr["head"]["sha"] == run["head_sha"]
            and pr["head"]["repo"]
            and pr["head"]["repo"]["id"] == head_repository["id"]
            and pr["head"]["ref"] == run["head_branch"]
        ):
            matches.append(pr)
    if len(matches) != 1:
        print(f"No unique, current open PR for run {run['id']}; found {len(matches)}")
        return None
    return matches[0]


def run_attempt_url(repository: str, run_id: int, attempt: int) -> str:
    return f"https://github.com/{repository}/actions/runs/{run_id}/attempts/{attempt}"


def comment_header(repository: str, run_id: int, attempt: int, workflow: str, head_sha: str) -> str:
    """First line of the diagnosis comment, which the agent copies verbatim.

    gh-aw removes HTML comments from ``add-comment`` bodies, so a hidden marker would not
    survive; the visible link to the run attempt is what ``find_comment`` looks for.
    """
    return (
        f"**CI Doctor - Precommit:** [run {run_id}, attempt {attempt}]({run_attempt_url(repository, run_id, attempt)})"
        f" of `{workflow}` at commit `{head_sha[:12]}`"
    )


def memory_record_path(run_id: int, attempt: int) -> str:
    """Repo-memory file of one run attempt; investigating the attempt again rewrites this file."""
    return f"investigations/{run_id}-{attempt}.json"


def find_comment(api: API, pr_number: int, run_id: int, attempt: int) -> dict | None:
    """Return the bot comment that links this run attempt, which marks it as already investigated."""
    link = re.compile(re.escape(run_attempt_url(api.repository, run_id, attempt)) + r"(?![0-9])")
    for comment in api.pages(f"issues/{pr_number}/comments"):
        if comment["user"]["login"] == "github-actions[bot]" and link.search(comment["body"]):
            return comment
    return None
