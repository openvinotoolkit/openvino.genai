# Contributing
1. See [pull_request_template.md](/.github/pull_request_template.md) for pull request (PR) requirements.
2. See [BUILD.md](/src/docs/BUILD.md) for instructions on how to build `OpenVINO™ GenAI`.
3. Code style is determined by the file the change is made in. If ambiguous, look into the neighboring files of the same type. In case of contradiction, pick any of the options but stay consistent in your choice.
4. Don't push branches directly to the upstream repository. Once a branch is pushed to upstream, non-admins lose push access to it, preventing you from updating your changes. Instead, push to your fork and open PRs from there.
5. Your PR will be tested after one of the developers approves the tests run.
6. Branching policy is aligned with [OpenVINO's policy](https://github.com/openvinotoolkit/openvino/blob/71ee9cc42ec63b3affb2801dbbc4a77e6d8003f6/CONTRIBUTING_PR.md#branching-policy).
7. Contributions with use of AI must comply with [OpenVINO's AI Usage Policy](https://github.com/openvinotoolkit/openvino/blob/c4f4325c57977c684184e758449d1f8825ebbfd7/AI_USAGE_POLICY.md).

# Code Quality
This repository uses [pre-commit](https://pre-commit.com/) hooks to catch common issues early (JSON/YAML syntax errors, merge conflict markers, line endings, etc.).

To set up locally:

> **Note for Windows users:** Run `git config core.autocrlf input` first to avoid line-ending conflicts with the hooks.

```bash
pip install pre-commit
pre-commit install
```

After that, checks run automatically on every `git commit`. To run manually on changed files:
```bash
pre-commit run --from-ref origin/master --to-ref HEAD
```

# Agentic workflows

Edit the Markdown source in [workflows](workflows), then compile it using the
gh-aw version pinned by the [compilation check](workflows/agentic_workflows_check.yml):

```bash
gh aw compile .github/workflows/<workflow>.md --validate
```

For CI Doctor Precommit, use the commands in the next section. Commit each
`.lock.yml` with its Markdown source and include any compiler changes to
[actions-lock.json](aw/actions-lock.json). If you change a shared import or a
custom agent definition, regenerate all affected workflow locks. Do not edit
generated workflow locks directly.

# Precommit CI Doctor

The source for the automatic PR failure investigator is
[ci-doctor-precommit.md](workflows/ci-doctor-precommit.md). Its scripts in
[scripts/ci-doctor/precommit](scripts/ci-doctor/precommit) run without third-party Python
dependencies:

| Script | Purpose |
|---|---|
| `prepare.py` | Entry point of the pre-agent `prepare` job: builds the evidence snapshot |
| `retry.py` | Entry point of the `retry-precommit` safe-output job: validates transient evidence and requests a guarded retry |
| `logs.py` | Error hints, redaction, failure signatures, router summary |
| `pipeline.py` | Monitored workflows, run eligibility, PR resolution, and run-attempt comment link |
| `api.py` | GitHub REST client and bounded job log download (not `github.py`, which would shadow PyGithub) |

The workflow monitors only the Linux, macOS, Manylinux
2_28 and Windows workflows named in its trigger; push and merge-queue runs are
excluded.

Before inference, a script resolves the current open PR, checks the exact run
attempt, skips attempts that already have a doctor comment (identified by the
visible run-attempt URL in a `github-actions[bot]` comment), downloads up to 12
failed-job logs (4 MiB each), and extracts bounded error hints and failure signatures.
Missing, omitted and truncated logs are reported explicitly. A sanitized
pre-activation summary feeds `model: router`, with an economical shortlist and
one stronger model for ambiguous failures. Routing observations use gh-aw's
separate `memory/adaptive-routing/ci-doctor-precommit` branch.

The agent has a 10-minute timeout and fixed log/source/search budgets. The
built-in `safe-outputs.add-comment` handler posts at most one diagnosis comment,
with `target: "*"`. Because the `workflow_run` trigger has no PR context, the
agent supplies `item_number` from the script-written `snapshot.json`; gh-aw cannot
mechanically verify it matches that snapshot value. A numeric/expression target
would enforce the PR number but is not used because this workflow requires `"*"`.
The visible run-attempt link in the comment header is used for deduplication
because gh-aw strips HTML comments from agent-authored comment bodies.
The handler sanitizes and re-renders Markdown; the report prompt asks for a
bounded number of links and avoids hidden markers. `hide-older-comments` and
`replace-older-comments` are intentionally not enabled, so investigations from
different precommit workflows do not hide or replace each other's comments.

Findings are persisted by gh-aw's `tools.repo-memory` on the orphan branch
`memory/ci-doctor-precommit` (not a copy of the source tree); the workflow does
not publish the branch itself. Memory writes are keyed by the investigated run
attempt: `prepare.py` stores the path `investigations/<run_id>-<attempt>.json`
as `memory_file` in `snapshot.json`, and the agent writes one single-line JSON
record (run, attempt, PR, signatures, category, confidence, summary,
remediation) to exactly that path in the mounted memory directory. A repeated
doctor run for the same attempt, for example after the memory push succeeded but
the PR comment failed, overwrites that file instead of adding a second record.
gh-aw validates the extension, glob, size and field schema, a validation script
rejects every file whose name is not `<run_id>-<attempt>.json` or disagrees with
the `run_id` and `attempt` inside it, and a trusted job pushes the commit.
Earlier records are only an untrusted hint for recurring signatures. The memory
record does not contain the retry outcome; it is written to the retry job summary.
Raw log artifacts expire after three days.

`max-file-count` limits the files changed by one run, not the size of the
branch. gh-aw never deletes memory files, so the branch grows by about 1 KB per
investigated attempt; prune old records with plain `git` on the branch when it
gets too large. To investigate an attempt again, or to backfill a record whose
memory push failed after the comment was posted, delete the doctor comment of
that attempt and re-run the doctor workflow; the record of the attempt is
overwritten.

Automatic retries use `rerun-failed-jobs` only on attempt 1, only if every
primary failure has agent-confirmed transient evidence from a failed step in
a complete log, and only while the PR head and run attempt remain current.
The `retry-precommit` job rechecks run state immediately before requesting a
retry. Its outcome is recorded in the job summary because it is not known when
the independent add-comment safe output renders the diagnosis. Mixed failures,
unknown causes, cancellations and missing logs require human triage. The existing
known-error rerunner is unchanged.

The workflow requires the same Copilot authentication as the existing agentic
workflows (`COPILOT_GITHUB_TOKEN`), and repository policy must allow the
safe-output jobs' scoped Actions and PR permissions. Only trusted
`github.workflow_sha` scripts are executed; PR code and downloaded logs are
never executed.

Local validation (the unit tests also reside in the existing Test Matrices
Scripts discovery directory):

```bash
python3 -m unittest discover -s .github/scripts/tests -p 'ci_doctor_precommit_test.py' -v
gh aw lint .github/workflows/ci-doctor-precommit.md
gh aw compile ci-doctor-precommit --no-lint --validate
```

The memory validation script in the workflow frontmatter is covered by gh-aw's
safe-update review: after it changes, `gh aw compile` refuses to rewrite the lock
file until the change is approved. Review the script (it must only read the
temporary copy of the memory files it runs in) and compile with
`gh aw compile ci-doctor-precommit --no-lint --approve`.

The branch filter intentionally covers arbitrary PR head names, so gh-aw's
generated-Actions `workflow-run-scope` linter rejects `["**"]`
(`CTR-021`). The authored workflow includes a narrowly scoped acknowledgement;
`gh aw lint` validates the source and honors it. Compile with `--no-lint` to
generate the lock file without re-linting the generated AST, which drops source
comments. The compiler's structural validation remains enabled. Do not replace
the branch filter with `master` or `releases/**`: observed PR runs use arbitrary
head names, which would silently disable precommit investigations.

# New feature contribution
In order to get accepted PR with new features, the following list of items MUST be completed. Otherwise, PR will be rejected.
1. Proof of Concept (PoC) pipeline including model preparation step using `optimum-intel` and `GenAI` inference implementation.
2. Pass architectural review with
    1. API proposal for `optimum-intel` and `GenAI`
    2. Working PoC
    3. Command line arguments for model conversion with `optimum-cli export openvino`
    4. `GenAI` sample
