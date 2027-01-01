"""Fail unless every non-merge commit in a range is a Conventional Commit with a short subject.

Attribution trailers are optional.

    python -m checks.commit_messages BASE..HEAD
"""

from __future__ import annotations

import re
import subprocess
import sys

TYPES = "feat|fix|test|refactor|chore|docs|ci|style|perf|build|revert"
SUBJECT = re.compile(rf"^({TYPES})(\([a-z0-9._/-]+\))?!?: \S.{{0,70}}$")
MAX_SUBJECT = 72


def problems(message: str) -> list[str]:
    lines = message.strip("\n").splitlines()
    subject = lines[0] if lines else ""
    out = []
    if len(subject) > MAX_SUBJECT:
        out.append(f"subject longer than {MAX_SUBJECT}")
    if not SUBJECT.match(subject):
        out.append("subject is not Conventional Commits: type(scope): description")
    return out


def commits(rev_range: str) -> list[tuple[str, str]]:
    out = subprocess.run(["git", "log", "--no-merges", "--format=%H%x00%B%x01", rev_range],
                         capture_output=True, text=True, check=True).stdout
    rows: list[tuple[str, str]] = []
    for c in out.split("\x01"):
        if c.strip():
            sha, msg = c.strip("\n").split("\x00", 1)
            rows.append((sha, msg))
    return rows


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    bad = 0
    for sha, msg in commits(argv[0]):
        for p in problems(msg):
            bad += 1
            print(f"{sha[:10]} {msg.splitlines()[0][:60]!r}: {p}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
