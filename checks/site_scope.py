"""Does a pull request change only the website? CI then runs just the quick checks (.github/workflows/ci.yml, job `scope`).

    python3 checks/site_scope.py --root CHECKOUT BASE HEAD      # prints true or false

True only when every path that differs between the merge base and HEAD is an ordinary file under ``site/`` that is not Python (tests scan every
``*.py``). Anything else, and any
doubt (bad commit ids, a git error, no change, more than one merge base, a link or submodule), is false: everything runs. A move out of
or into ``site/`` counts as a removal and an addition, so the outside path is seen. Standard library only; CI runs the base commit's copy.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

PREFIX = b"site/"
PLAIN_MODES = {b"000000", b"100644", b"100755"}  # absent or an ordinary file: no symlink (120000), no submodule (160000)
QUICK_JOBS = frozenset({"scope", "checks", "site"})  # the jobs of ci.yml that a website-only pull request runs
FULL_SKIPS = frozenset({"site"})  # the job that a full run leaves out: its tests are in the full suites
_SHA = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")


def skipped_jobs(jobs: Iterable[str], site_only: bool) -> set[str]:
    """Which of ``jobs`` must report 'skipped'; every other one must report 'success'."""
    return set(jobs) - QUICK_JOBS if site_only else set(jobs) & FULL_SKIPS


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True).stdout


def site_only(root: Path, base: str, head: str) -> bool:
    if not (_SHA.fullmatch(base) and _SHA.fullmatch(head)):
        return False
    try:
        bases = _git(root, "merge-base", "--all", base, head).split()
        if len(bases) != 1:
            return False
        raw = _git(root, "diff", "--raw", "-z", "--no-renames", "--no-relative", "--ignore-submodules=none", "--no-ext-diff",
                   bases[0].decode(), head, "--")
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"site_scope: git failed, so everything runs: {exc}", file=sys.stderr)
        return False
    # Without renames each change is two fields: ":old_mode new_mode old_id new_id status" and the path.
    fields = raw.split(b"\0")
    if fields.pop() != b"" or not fields or len(fields) % 2:
        return False
    for meta, path in zip(fields[::2], fields[1::2], strict=True):
        words = meta.removeprefix(b":").split()
        if not meta.startswith(b":") or len(words) != 5 or not set(words[:2]) <= PLAIN_MODES or not path.startswith(PREFIX) or path.endswith(b".py"):
            return False
    return True


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[0] != "--root":
        print(__doc__, file=sys.stderr)
        return 2
    print("true" if site_only(Path(argv[1]), argv[2], argv[3]) else "false")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
