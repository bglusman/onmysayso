"""Detect a direct push to main: fail when the pushed head commit has no associated pull request.

Protect the branch as well: this is detection, not prevention. Runs on push to main.
Needs GITHUB_TOKEN (pull-requests: read) and GITHUB_REPOSITORY; the token is sent, never printed.

    python -m checks.main_push_guard SHA [BEFORE]

BEFORE is what main pointed to until this push. When the two have no commit in common, the whole history was put in anew (as when this
repository was published): there is no pull request for that, and it passes. Any other forced push is judged like a direct one.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any


def _get(path: str) -> Any:
    req = urllib.request.Request(f"https://api.github.com/repos/{path}", headers={
        "Accept": "application/vnd.github+json", "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
        "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def github_pulls(repo: str, sha: str) -> list[dict[str, Any]]:
    return _get(f"{repo}/commits/{sha}/pulls")


def new_history(repo: str, before: str, sha: str, get: Callable[[str], Any] = _get) -> bool:
    """Whether GitHub says that ``before`` and ``sha`` have no commit in common. Any other answer counts as no."""
    try:
        get(f"{repo}/compare/{before}...{sha}")
    except urllib.error.HTTPError as e:
        return e.code == 404 and b"no common ancestor" in e.read().lower()
    return False


def check(repo: str, sha: str, pulls: Callable[[str, str], list[dict[str, Any]]] = github_pulls) -> str | None:
    merged = [p for p in pulls(repo, sha) if p.get("merged_at") and p.get("base", {}).get("ref") == "main"]
    if merged:
        return None
    return f"{sha[:10]} reached main without a merged pull request (direct push?)"


def main(argv: list[str]) -> int:
    repo = os.environ["GITHUB_REPOSITORY"]
    err = check(repo, argv[0])
    if err and len(argv) > 1 and new_history(repo, argv[1], argv[0]):
        print("ok: main got a new history, with no commit of the old one")
        return 0
    if err:
        print(err)
        return 1
    print("ok: pushed head came from a merged PR")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
