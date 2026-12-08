"""Detect a direct push to main: fail when the pushed head commit has no associated pull request.

Protect the branch as well: this is detection, not prevention. Runs on push to main.
Needs GITHUB_TOKEN (pull-requests: read) and GITHUB_REPOSITORY; the token is sent, never printed.

    python -m checks.main_push_guard SHA
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Callable
from typing import Any


def github_pulls(repo: str, sha: str) -> list[dict[str, Any]]:
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/commits/{sha}/pulls", headers={
        "Accept": "application/vnd.github+json", "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
        "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def check(repo: str, sha: str, pulls: Callable[[str, str], list[dict[str, Any]]] = github_pulls) -> str | None:
    merged = [p for p in pulls(repo, sha) if p.get("merged_at") and p.get("base", {}).get("ref") == "main"]
    if merged:
        return None
    return f"{sha[:10]} reached main without a merged pull request (direct push?)"


def main(argv: list[str]) -> int:
    err = check(os.environ["GITHUB_REPOSITORY"], argv[0])
    if err:
        print(err)
        return 1
    print("ok: pushed head came from a merged PR")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
