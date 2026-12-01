---
description: |
  Custom safe-output job for the CI Doctor Post-Commit workflow. Sends a CI
  failure investigation summary to Microsoft Teams.
safe-outputs:
  jobs:
    notify-teams:
      description: "Send a CI failure investigation summary to Microsoft Teams. Call this exactly once at the end of the investigation with a concise title and a thorough description of the failure."
      runs-on: ubuntu-latest
      output: "Notification sent to Microsoft Teams."
      permissions:
        contents: read
      inputs:
        title:
          description: "Short, searchable description of the failure (e.g. 'VLM pipeline Python tests fail on generated text comparison'). No PR/run numbers."
          required: true
          type: string
        failed_workflow:
          description: "Name of the GitHub Actions workflow that failed (as reported by `get_workflow_run`, e.g. 'Linux (Ubuntu 22.04, Python 3.11)'). Do NOT pass the CI Doctor workflow's own name."
          required: true
          type: string
        pipeline_url:
          description: "URL of the failed GitHub Actions workflow run."
          required: true
          type: string
        description:
          description: "Thorough markdown description of the problem: root cause, failed jobs, key error messages, and recommended actions."
          required: true
          type: string
        pr_number:
          description: "Pull request number if the failing commit can be traced back to a merged PR. Omit otherwise."
          required: false
          type: string
          default: "not_found"
        pr_url:
          description: "Pull request URL if the failing commit can be traced back to a merged PR. Omit otherwise."
          required: false
          type: string
          default: "not_found"
        author:
          description: "GitHub login of the PR author or commit author, if known. Omit otherwise."
          required: false
          type: string
          default: "not_found"
        db_entries:
          description: "Total number of unique entries currently in the CI Doctor investigation database (count of distinct investigation files under `/tmp/gh-aw/repo-memory/default/post-commit/investigations/`, including the one created by this run). Report as a non-negative integer encoded as a string."
          required: true
          type: string
        occurrence_count:
          description: "How many times this same issue has been recorded in the CI Doctor database, including the current investigation. Compute by matching the current failure signature (normalized error message + failure category, job-agnostic) against prior investigation/pattern files under `/tmp/gh-aw/repo-memory/default/post-commit/`. Must be >= 1. Report as a positive integer encoded as a string."
          required: true
          type: string
        statistics:
          description: "Markdown-formatted statistics summary of the CI Doctor pattern database, uploaded as the statistics workflow artifact (NOT rendered in the Teams card). Must include a table (or list) of every known failure pattern with: pattern signature/title, total reproduction count, first-seen timestamp (UTC, ISO 8601), and last-seen timestamp (UTC, ISO 8601). Sort patterns by reproduction count descending. Compute from files under `/tmp/gh-aw/repo-memory/default/post-commit/investigations/` and `/tmp/gh-aw/repo-memory/default/post-commit/patterns/`. Keep concise (top 20 patterns max)."
          required: true
          type: string
        statistics_json:
          description: "Full statistics database serialized as a compact JSON string. Must be a JSON object of the form {\"generated_at\": <ISO8601 UTC>, \"total_patterns\": <int>, \"total_investigations\": <int>, \"patterns\": [{\"signature\": <str>, \"title\": <str>, \"category\": <str>, \"count\": <int>, \"first_seen\": <ISO8601 UTC>, \"last_seen\": <ISO8601 UTC>, \"recent_run_urls\": [<str>, ...]}]}. Include ALL known patterns, not just the top N. This payload is uploaded as a workflow artifact for offline analysis."
          required: true
          type: string
      steps:
        - name: Checkout CI Doctor scripts
          uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
          with:
            sparse-checkout: .github/scripts/ci-doctor
            persist-credentials: false
        - name: Set up Python
          uses: actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97  # v7.0.0
          with:
            python-version: '3.13'
        - name: Send Teams notification
          env:
            TEAMS_WEBHOOK_URL: ${{ secrets.TEAMS_WEBHOOK_URL }}
          run: python .github/scripts/ci-doctor/notify_teams.py

        - name: Upload statistics artifact
          if: always()
          uses: actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a  # v7.0.1
          with:
            name: ci-doctor-post-commit-statistics
            path: ${{ runner.temp }}/ci-doctor-post-commit-statistics
            if-no-files-found: ignore
            retention-days: 90
---

# CI Doctor — Teams Notification Job

Definition of the `notify-teams` custom safe-output job used by the CI Doctor
Post-Commit workflow. Import it via `imports:` in the workflow's frontmatter.
