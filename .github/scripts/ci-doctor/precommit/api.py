# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Standard-library GitHub REST client for the precommit CI Doctor scripts.

Named ``api`` rather than ``github`` so that it cannot shadow the PyGithub
``github`` package used by the scripts in ``.github/scripts/ci-doctor``.
"""

from __future__ import annotations

import io
import json
import os
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zipfile

MAX_LOG_BYTES = 4 * 1024 * 1024
MAX_LOG_ARCHIVE_BYTES = 16 * 1024 * 1024


def require_env(name: str) -> str:
    """Return a non-empty environment variable or exit with a message."""
    value = os.environ.get(name, "")
    if not value:
        sys.exit(f"{name} is not configured")
    return value


class API:
    def __init__(self, repository: str, token: str):
        self.repository = repository
        self.token = token

    def request(self, path: str, data: Any = None, method: str = "GET", missing_ok: bool = False) -> Any:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{self.repository}/{path}",
            data=None if data is None else json.dumps(data).encode(),
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "genai-ci-doctor-precommit",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                content = response.read()
                return json.loads(content) if content else None
        except urllib.error.HTTPError as error:
            if missing_ok and error.code == 404:
                return None
            raise

    def pages(self, path: str, key: str | None = None) -> list[dict]:
        result = []
        separator = "&" if "?" in path else "?"
        for page in range(1, 21):
            data = self.request(f"{path}{separator}per_page=100&page={page}")
            entries = data[key] if key else data
            result.extend(entries)
            if len(entries) < 100:
                return result
        raise RuntimeError(f"Pagination budget exceeded for {path}")

    def log(self, job_id: int) -> tuple[str, bool]:
        # GitHub's log endpoint redirects to signed storage. Never forward the token there.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        request = urllib.request.Request(
            f"https://api.github.com/repos/{self.repository}/actions/jobs/{job_id}/logs",
            headers={"Authorization": f"Bearer {self.token}", "User-Agent": "genai-ci-doctor-precommit"},
        )
        try:
            with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
                archive_bytes = response.read(MAX_LOG_ARCHIVE_BYTES + 1)
        except urllib.error.HTTPError as error:
            if error.code != 302:
                raise
            location = error.headers["Location"]
            if urllib.parse.urlsplit(location).scheme != "https":
                raise ValueError("Log redirect must use HTTPS")
            with urllib.request.urlopen(location, timeout=30) as response:
                archive_bytes = response.read(MAX_LOG_ARCHIVE_BYTES + 1)
        if len(archive_bytes) > MAX_LOG_ARCHIVE_BYTES:
            return "", True
        try:
            with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
                parts = []
                remaining = MAX_LOG_BYTES
                for member in sorted(archive.infolist(), key=lambda entry: entry.filename):
                    if member.is_dir() or not member.filename.lower().endswith(".txt"):
                        continue
                    if remaining <= 0:
                        return "\n".join(parts), True
                    with archive.open(member) as handle:
                        content = handle.read(remaining + 1)
                    if len(content) > remaining or member.file_size > remaining:
                        parts.append(content[:remaining].decode("utf-8", "replace"))
                        return "\n".join(parts), True
                    parts.append(content.decode("utf-8", "replace"))
                    remaining -= len(content)
                if not parts:
                    raise ValueError("GitHub Actions log archive contains no text logs")
                return "\n".join(parts), False
        except zipfile.BadZipFile as error:
            raise ValueError("GitHub returned an invalid Actions log archive") from error
