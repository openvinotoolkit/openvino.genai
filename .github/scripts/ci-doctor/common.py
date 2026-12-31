# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the CI Doctor scripts.

Imported by the sibling scripts in this directory. They run as
``python .github/scripts/ci-doctor/<name>.py``, so this module's
directory is on ``sys.path`` and a plain ``import common`` resolves here.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def read_agent_item(item_type: str) -> dict[str, Any]:
    """Return the last agent-output item of ``item_type`` (exits if absent).

    The agent output path is taken from ``GH_AW_AGENT_OUTPUT``.
    """
    agent_output = os.environ.get("GH_AW_AGENT_OUTPUT", "")
    if not agent_output or not os.path.isfile(agent_output):
        sys.exit("No agent output found at GH_AW_AGENT_OUTPUT")

    with open(agent_output, encoding="utf-8") as handle:
        items = json.load(handle).get("items", [])

    matching = [item for item in items if item.get("type") == item_type]
    if not matching:
        sys.exit(f"No {item_type} item present in agent output")
    return matching[-1]


def require_env(name: str, message: str | None = None) -> str:
    """Return a non-empty environment variable ``name`` or exit with a message."""
    value = os.environ.get(name, "")
    if not value:
        sys.exit(message or f"{name} is not configured")
    return value


def post_adaptive_card(webhook_url: str, body: list[dict[str, Any]]) -> None:
    """POST an Adaptive Card ``body`` to a Microsoft Teams incoming webhook."""
    payload = {
        "type": "message",
        "attachments": [
            {
                "contentType": "application/vnd.microsoft.card.adaptive",
                "content": {
                    "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                    "type": "AdaptiveCard",
                    "version": "1.4",
                    "body": body,
                },
            }
        ],
    }
    if urllib.parse.urlsplit(webhook_url).scheme != "https":
        sys.exit(f"Teams webhook URL must use https, got: '{webhook_url}'")
    request = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request) as response:  # nosec B310 - scheme restricted to https above
            print(f"Teams webhook responded with HTTP {response.status}: {response.read().decode('utf-8', 'replace')}")
    except urllib.error.HTTPError as error:
        sys.exit(f"Teams webhook failed with HTTP {error.code}: {error.read().decode('utf-8', 'replace')}")
