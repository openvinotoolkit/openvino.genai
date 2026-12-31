# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Heuristic error hints, redaction and failure signatures for downloaded job logs."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import hashlib
import re

MAX_HINTS = 20
ERROR_RE = re.compile(
    r"error\b|fatal\b|exception\b|traceback|assertion|FAILED|timed? out|"
    r"connection reset|temporary failure|HTTP.*\b50[234]\b|no space left",
    re.IGNORECASE,
)
TRANSIENT_RE = re.compile(
    r"connection reset by peer|temporary failure in name resolution|"
    r"TLS handshake timeout|HTTP(?:Error| error| status)?[: ]+(?:502|503|504)\b|"
    r"\b(?:502 Bad Gateway|503 Service Unavailable|504 Gateway Timeout)\b",
    re.IGNORECASE,
)
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_-]*(?:token|password|secret|authorization|api[_-]?key)[A-Za-z0-9_-]*)"
    r"(\s*[:=]\s*)([\"']?)[^\s,;\"']+"
)
BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/-]+=*")
TOKEN_RE = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,})\b")
URL_QUERY_RE = re.compile(r"([?&][^=\s]+)=([^&\s]+)")


def failed_step(line: str, steps: list[dict]) -> str | None:
    try:
        # Actions emits seven fractional digits; Python 3.10 accepts at most six.
        value = re.sub(r"(\.\d{6})\d+", r"\1", line.split(" ", 1)[0])
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    for step in steps:
        if step["conclusion"] != "failure" or not step.get("started_at") or not step.get("completed_at"):
            continue
        start = datetime.fromisoformat(step["started_at"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(step["completed_at"].replace("Z", "+00:00"))
        if timestamp.tzinfo is not None and start <= timestamp <= end:
            return step["name"]
    return None


def hints(text: str, steps: list[dict]) -> list[dict]:
    matches: deque[dict] = deque(maxlen=MAX_HINTS)
    for number, raw in enumerate(text.splitlines(), 1):
        line = redact_log_line(ANSI_RE.sub("", raw))
        if ERROR_RE.search(line):
            matches.append(
                {
                    "line": number,
                    "text": line[:600],
                    "failed_step": failed_step(line, steps),
                    "transient": bool(TRANSIENT_RE.search(line[:600])),
                }
            )
    return list(matches)


def redact_log_line(line: str) -> str:
    """Keep useful error context while removing common credential forms."""
    line = SECRET_ASSIGNMENT_RE.sub(r"\1\2[REDACTED]", line)
    line = BEARER_RE.sub(r"\1[REDACTED]", line)
    line = TOKEN_RE.sub("[REDACTED]", line)
    return URL_QUERY_RE.sub(r"\1=[REDACTED]", line)


def redact_log(text: str) -> str:
    return "\n".join(redact_log_line(ANSI_RE.sub("", line)) for line in text.splitlines())


def signature(job: dict) -> str:
    evidence = [hint["text"] for hint in job["hints"] if hint["failed_step"]]
    if not evidence:
        # No evidence must not collapse unrelated jobs into one apparent failure.
        return f"unknown-{job['id']}"
    normalized = re.sub(r"^\S+\s+", "", evidence[-1])
    normalized = re.sub(r"0x[0-9a-fA-F]+|\b\d+\b", "#", normalized)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def routing_summary(jobs: list[dict]) -> str:
    text = " | ".join(
        f"{job['name']}: "
        f"{next((hint['text'] for hint in reversed(job['hints']) if hint['failed_step']), job['log_status'])}"
        for job in jobs[:4]
    )
    text = re.sub(r"[^\x20-\x7e]", " ", text)
    # The router sees the rendered prompt, not the downloaded files.
    return re.sub(r"[`{}<>$]", "", text)[:1800]
