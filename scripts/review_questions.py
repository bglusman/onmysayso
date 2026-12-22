"""Prepare and record operator-led reviews of consented game excerpts."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import stat
import tempfile
from pathlib import Path

FAULTS = (None, "silence", "hesitation", "repetition", "more than one question",
          "a statement", "a non sequitur", "rhetoric")


def private_directory(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Review directories must be private and owned by the current user")


def validate(data: object) -> dict:
    if not isinstance(data, dict) or set(data) != {"consent", "exchanges"}:
        raise ValueError("Invalid review envelope")
    if data["consent"] != "all-human-players-opted-in-to-cloud":
        raise ValueError("Missing consent")
    exchanges = data["exchanges"]
    if not isinstance(exchanges, list) or not 1 <= len(exchanges) <= 24:
        raise ValueError("Invalid exchange count")
    for item in exchanges:
        if not isinstance(item, dict) or set(item) != {"player", "role", "previous", "reply", "fault", "points", "games", "sets"}:
            raise ValueError("Invalid exchange")
        if type(item["player"]) is not int or item["player"] not in (1, 2) or item["role"] not in ("human", "ai"):
            raise ValueError("Invalid player")
        if any(not isinstance(item[k], str) or len(item[k]) > 500 for k in ("previous", "reply")):
            raise ValueError("Invalid dialogue")
        if item["fault"] not in FAULTS:
            raise ValueError("Invalid fault")
        for key in ("points", "games", "sets"):
            if not isinstance(item[key], list) or len(item[key]) != 2 or any(
                type(n) is not int or not 0 <= n <= 10000 for n in item[key]
            ):
                raise ValueError("Invalid score")
    return data


def read_private_file(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Review must be an owned regular file")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Review exceeds size limit")
        return data


def prepare(root: Path) -> Path | None:
    private_directory(root)
    queue = root / "queue"
    private_directory(queue)
    if any(queue.glob("*.processing")):
        raise RuntimeError("A review is already pending; record it before preparing another")
    for source in sorted(queue.glob("*.json")):
        if not re.fullmatch(r"[0-9a-f]{32}", source.stem):
            raise ValueError("Invalid review ID")
        data = validate(json.loads(read_private_file(source, 100_000)))
        if not data:
            raise ValueError("Invalid review")
        claimed = source.with_suffix(".processing")
        source.rename(claimed)
        return claimed
    return None


def record(root: Path, review_id: str, report: Path) -> Path:
    private_directory(root)
    queue, reports = root / "queue", root / "reports"
    private_directory(queue)
    if not re.fullmatch(r"[0-9a-f]{32}", review_id):
        raise ValueError("Invalid review ID")
    claimed = queue / (review_id + ".processing")
    validate(json.loads(read_private_file(claimed, 100_000)))
    content = read_private_file(report, 100_000)
    if not content.strip():
        raise ValueError("Empty review report")
    reports.mkdir(mode=0o700, exist_ok=True)
    private_directory(reports)
    fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=reports)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        target = reports / (review_id + ".md")
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    claimed.unlink()
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, type=Path, help="private game-reviews directory")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare")
    save = actions.add_parser("record")
    save.add_argument("id")
    save.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        private_directory(args.site)
        fd = os.open(args.site / ".worker.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = prepare(args.site) if args.action == "prepare" else record(args.site, args.id, args.report)
            print(result if result else "No queued reviews")
        finally:
            os.close(fd)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Review operation failed: {type(error).__name__}\n")


if __name__ == "__main__":
    main()
