# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests, also discovered by the Test Matrices Scripts pytest job."""

import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import urllib.error
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci-doctor" / "precommit"))
import api as github_api
import logs
import pipeline
import prepare as prepare_job
import retry as retry_job


class PrecommitTests(unittest.TestCase):
    def setUp(self):
        self.run = {
            "id": 101,
            "name": "Linux (Ubuntu 22.04, Python 3.11)",
            "path": ".github/workflows/linux.yml",
            "event": "pull_request",
            "status": "completed",
            "conclusion": "failure",
            "run_attempt": 1,
            "head_sha": "a" * 40,
            "head_branch": "feature/try-precommit",
            "head_repository": {"id": 7, "full_name": "contributor/openvino.genai"},
            "pull_requests": [{"number": 42}],
        }
        self.pr = {
            "number": 42,
            "state": "open",
            "base": {"repo": {"full_name": "owner/repo"}},
            "head": {"sha": "a" * 40, "ref": "feature/try-precommit", "repo": {"id": 7}},
        }
        self.steps = [
            {"name": "setup", "conclusion": "success",
             "started_at": "2026-12-01T10:00:00Z", "completed_at": "2026-12-01T10:00:09Z"},
            {"name": "download", "conclusion": "failure",
             "started_at": "2026-12-01T10:00:10Z", "completed_at": "2026-12-01T10:00:20Z"},
        ]
        self.log = (
            "2026-12-01T10:00:05.0000000Z HTTP error 503\n"
            "2026-12-01T10:00:15.0000000Z HTTP error 503\n"
        )
        self.job = {
            "id": 202, "name": "download", "conclusion": "failure", "steps": self.steps,
        }
        self.status_job = {
            "id": 201,
            "name": "ci/gha_overall_status_linux",
            "conclusion": "failure",
            "steps": [],
        }
        self.snapshot = {
            "repository": "owner/repo",
            "run_id": 101,
            "attempt": 1,
            "workflow": self.run["name"],
            "head_sha": "a" * 40,
            "pr_number": 42,
            "comment_header": pipeline.comment_header(
                "owner/repo", 101, 1, self.run["name"], "a" * 40
            ),
            "jobs": [{
                "id": 202, "name": "download", "conclusion": "failure", "aggregate": False,
                "log_status": "complete", "hints": logs.hints(self.log, self.steps),
            }],
        }
        self.item = {
            "transient_evidence": '[{"job_id":202,"line":2}]',
        }
        self.api = Mock(spec=github_api.API)
        self.api.repository = "owner/repo"
        self.api.request.side_effect = self.request
        self.api.pages.side_effect = self.pages
        self.api.log.return_value = (self.log, False)
        self.summary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.summary_directory.cleanup)
        self.environment = patch.dict("os.environ", {
            "GITHUB_RUN_ID": "999",
            "GH_AW_SAFE_OUTPUTS_STAGED": "false",
            "GITHUB_STEP_SUMMARY": str(Path(self.summary_directory.name) / "summary.md"),
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.pull_candidates = []
        self.comments = []

    def request(self, path, data=None, method="GET", missing_ok=False):
        if path == "actions/runs/101":
            return copy.deepcopy(self.run)
        if path == "pulls/42":
            return copy.deepcopy(self.pr)
        if path in ("issues/42/comments", "issues/comments/7"):
            return {"html_url": "https://github.com/owner/repo/pull/42#issuecomment-1"}
        if path == "actions/runs/101/rerun-failed-jobs":
            return None
        raise AssertionError(f"Unexpected API call: {method} {path}")

    def pages(self, path, key=None):
        if path.startswith("actions/runs/101/attempts/"):
            return [self.job, self.status_job]
        if path.startswith("pulls?"):
            return self.pull_candidates
        if path == "issues/42/comments":
            return self.comments
        raise AssertionError(f"Unexpected paginated API call: {path}")

    def prepare(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(prepare_job, "output") as output:
            directory = Path(tmp)
            prepare_job.prepare(self.api, {"workflow_run": self.run}, directory)
            path = directory / "snapshot.json"
            snapshot = json.loads(path.read_text()) if path.exists() else None
        return snapshot, output

    def retry(self):
        return retry_job.retry(self.api, {"workflow_run": self.run}, self.snapshot, self.item)

    def test_prepare_extracts_attempt_specific_evidence(self):
        snapshot, output = self.prepare()
        self.api.pages.assert_any_call("actions/runs/101/attempts/1/jobs", "jobs")
        self.assertEqual(snapshot["jobs"][0]["hints"][1]["failed_step"], "download")
        self.assertIsNone(snapshot["jobs"][0]["hints"][0]["failed_step"])
        self.assertEqual(output.call_args.kwargs["should_investigate"], "true")

    def test_memory_record_is_keyed_by_run_attempt(self):
        snapshot, _ = self.prepare()
        self.assertEqual(snapshot["memory_file"], "investigations/101-1.json")
        self.assertIn("https://github.com/owner/repo/actions/runs/101/attempts/1", snapshot["comment_header"])
        self.assertEqual(self.prepare()[0]["memory_file"], snapshot["memory_file"])
        self.run["run_attempt"] = 2
        self.assertEqual(self.prepare()[0]["memory_file"], "investigations/101-2.json")

    def test_prepare_rejects_wrong_workflow_path(self):
        self.run["path"] = ".github/workflows/unrelated.yml"
        snapshot, output = self.prepare()
        self.assertIsNone(snapshot)
        self.api.log.assert_not_called()
        self.assertEqual(output.call_args.kwargs["should_investigate"], "false")

    def test_prepare_rejects_push_run(self):
        self.run["event"] = "push"
        snapshot, _ = self.prepare()
        self.assertIsNone(snapshot)
        self.api.log.assert_not_called()

    def test_prepare_skips_optional_failure_when_overall_status_passes(self):
        self.status_job["conclusion"] = "success"
        snapshot, output = self.prepare()
        self.assertIsNone(snapshot)
        self.api.log.assert_not_called()
        self.assertEqual(output.call_args.kwargs["should_investigate"], "false")

    def test_resolve_fork_pr_and_reject_stale_head(self):
        self.run["pull_requests"] = []
        self.pull_candidates = [{"number": 42}]
        self.assertEqual(pipeline.resolve_pr(self.api, self.run)["number"], 42)
        self.api.pages.assert_called_once_with(
            "pulls?state=open&head=contributor%2Fopenvino.genai%3Afeature%2Ftry-precommit"
        )
        self.pr["head"]["sha"] = "b" * 40
        self.assertIsNone(pipeline.resolve_pr(self.api, self.run))

    def test_resolve_pr_refuses_unknown_fork_repository(self):
        self.run["head_repository"] = None
        self.assertIsNone(pipeline.resolve_pr(self.api, self.run))
        self.api.pages.assert_not_called()

    def test_existing_doctor_comment_skips_only_its_own_run_attempt(self):
        def comment(login, run_id, attempt):
            return {
                "id": 7,
                "user": {"login": login},
                "body": f"[run link](https://github.com/owner/repo/actions/runs/{run_id}/attempts/{attempt})",
            }
        self.comments = [comment("github-actions[bot]", 101, 2), comment("contributor", 101, 1)]
        snapshot, _ = self.prepare()
        self.assertIsNotNone(snapshot)
        self.comments = [comment("github-actions[bot]", 101, 1)]
        snapshot, output = self.prepare()
        self.assertIsNone(snapshot)
        self.api.log.assert_called_once()
        self.assertEqual(output.call_args.kwargs["should_investigate"], "false")

    def test_log_budget_and_missing_logs_are_explicit(self):
        self.api.log.side_effect = urllib.error.HTTPError("logs", 410, "Gone", {}, None)
        snapshot, _ = self.prepare()
        self.assertEqual(snapshot["jobs"][0]["log_status"], "unavailable: HTTP 410")
        self.assertEqual(snapshot["needed_effort"], "high")
        self.api.log.side_effect = None
        with patch.object(prepare_job, "MAX_JOBS", 0):
            snapshot, _ = self.prepare()
        self.assertEqual(snapshot["jobs"][0]["log_status"], "omitted: job budget")

    def test_router_text_is_bounded_and_cannot_break_prompt_fence(self):
        job = self.snapshot["jobs"][0]
        job["name"] = "```\n${{ malicious }} <tag> " + "x" * 3000
        summary = logs.routing_summary([job])
        self.assertLessEqual(len(summary), 1800)
        self.assertFalse(any(char in summary for char in "\n\r`{}<>$"))

    def test_log_download_extracts_zip_and_redacts_hints(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr(
                "0_setup.txt",
                "2026-12-01T10:00:15.0000000Z HTTP error 503 token=ghp_" + "x" * 30 + " https://example.test?sig=private\n",
            )
        response = Mock()
        response.read.return_value = archive.getvalue()
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value.__enter__.return_value = response
            text, truncated = github_api.API("owner/repo", "secret").log(202)
        self.assertFalse(truncated)
        redacted = logs.redact_log(text)
        self.assertIn("[REDACTED]", logs.hints(redacted, self.steps)[0]["text"])
        self.assertNotIn("private", redacted)

    def test_passing_step_transient_hint_cannot_authorize_retry(self):
        self.item["transient_evidence"] = '[{"job_id":202,"line":1}]'
        with self.assertRaisesRegex(ValueError, "failed step"):
            retry_job.validate_evidence(self.item, self.snapshot)

    def test_truncated_logs_cannot_authorize_retry(self):
        self.snapshot["jobs"][0]["log_status"] = "truncated"
        with self.assertRaisesRegex(ValueError, "complete"):
            retry_job.validate_evidence(self.item, self.snapshot)

    def test_retry_targets_failed_jobs_and_returns_outcome(self):
        outcome = self.retry()
        self.api.request.assert_any_call("actions/runs/101/rerun-failed-jobs", {}, "POST")
        self.assertEqual(outcome, "requested: failed jobs only (not yet confirmed successful)")

    def test_mixed_failures_are_not_rerun(self):
        self.snapshot["jobs"].append({"id": 303, "aggregate": False})
        outcome = self.retry()
        self.assertIn("not all primary failures", outcome)
        self.assertFalse(any(call.args[0].endswith("rerun-failed-jobs") for call in self.api.request.call_args_list))

    def test_second_attempt_is_report_only(self):
        self.run["run_attempt"] = self.snapshot["attempt"] = 2
        self.assertIn("at most one", self.retry())

    def test_failed_rerun_fails_job(self):
        def request(path, *args, **kwargs):
            if path.endswith("/rerun-failed-jobs"):
                raise urllib.error.HTTPError("rerun", 403, "Forbidden", {}, None)
            return self.request(path, *args, **kwargs)
        self.api.request.side_effect = request
        with self.assertRaises(urllib.error.HTTPError):
            self.retry()
        summary = Path(self.summary_directory.name, "summary.md").read_text()
        self.assertIn("**Automatic retry:** failed: GitHub returned HTTP 403", summary)

    def test_stale_pr_gets_no_retry(self):
        self.pr["head"]["sha"] = "b" * 40
        self.assertIn("PR or run changed", self.retry())
        self.assertFalse(any(call.args[0].endswith("rerun-failed-jobs") for call in self.api.request.call_args_list))

    def test_mismatched_event_cannot_request_retry(self):
        self.snapshot["run_id"] = 666
        with self.assertRaisesRegex(ValueError, "triggering run"):
            self.retry()
        self.api.request.assert_not_called()

    def test_other_rerunner_wins_race(self):
        count = 0
        def request(path, *args, **kwargs):
            nonlocal count
            result = self.request(path, *args, **kwargs)
            if path == "actions/runs/101":
                count += 1
                if count == 2:
                    result["status"] = "in_progress"
            return result
        self.api.request.side_effect = request
        self.assertIn("another rerunner", self.retry())

    def test_new_pr_head_before_retry_is_not_rerun(self):
        run_reads = 0

        def request(path, *args, **kwargs):
            nonlocal run_reads
            result = self.request(path, *args, **kwargs)
            if path == "actions/runs/101":
                run_reads += 1
                if run_reads == 2:
                    result["head_sha"] = "b" * 40
                    self.pr["head"]["sha"] = "b" * 40
            return result

        self.api.request.side_effect = request
        self.assertIn("superseded", self.retry())
        self.assertFalse(any(call.args[0].endswith("rerun-failed-jobs") for call in self.api.request.call_args_list))

    def test_visible_run_attempt_link_is_dedupe_key_and_attempts_do_not_overlap(self):
        first = "https://github.com/owner/repo/actions/runs/101/attempts/1"
        second = "https://github.com/owner/repo/actions/runs/101/attempts/10"
        self.comments = [
            {"user": {"login": "github-actions[bot]"}, "body": f"Report for {second}"}
        ]
        self.assertIsNone(pipeline.find_comment(self.api, 42, 101, 1))
        self.comments[0]["body"] = f"Report for {first}"
        self.assertEqual(pipeline.find_comment(self.api, 42, 101, 1), self.comments[0])

    def test_retry_evidence_must_cover_all_primary_jobs(self):
        self.snapshot["jobs"].append({
            "id": 303, "conclusion": "failure", "aggregate": False,
            "log_status": "complete", "hints": [],
        })
        self.assertIn("not all primary failures", self.retry())


if __name__ == "__main__":
    unittest.main()
