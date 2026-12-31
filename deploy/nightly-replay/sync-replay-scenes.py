#!/usr/bin/env python3
"""Copy only local simhouse scene YAMLs (<12hex>.yaml) from the core state dir into the replay state dir.

Run by systemd ExecStartPre=+ before the unprivileged nightly replay service starts.
Never copies marked-moments/, memory, request-log/, or symlinks.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

_SCENE_RE = re.compile(r"^[0-9a-f]{12}\.yaml$")
_SCENES_SUBDIR = "local-scenes"


def _ensure_owned_dir(path: Path, uid: int, gid: int) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing symlink directory: {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"not a directory: {path}")
    if (info.st_uid, info.st_gid) != (uid, gid):
        os.chown(path, uid, gid)
    os.chmod(path, 0o700)


def _read_regular_nofollow(path: Path) -> bytes | None:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                return None
            return fh.read()
    except OSError:
        return None


def _write_atomic_owned(path: Path, data: bytes, uid: int, gid: int) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        info = os.lstat(tmp_name)
        if (info.st_uid, info.st_gid) != (uid, gid):
            os.chown(tmp_name, uid, gid)
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    finally:
        if os.path.lexists(tmp_name):
            os.unlink(tmp_name)


def sync_scenes(source_dir: Path, dest_dir: Path) -> int:
    # With DynamicUser= systemd makes /var/lib/<name> a link into /var/lib/private: these two are followed, nothing below them is.
    source_dir, dest_dir = source_dir.resolve(), dest_dir.resolve()
    if not dest_dir.is_dir():
        raise ValueError(f"destination state directory does not exist: {dest_dir}")
    dest_info = dest_dir.lstat()
    uid, gid = dest_info.st_uid, dest_info.st_gid

    dst_scenes = dest_dir / _SCENES_SUBDIR
    _ensure_owned_dir(dst_scenes, uid, gid)

    src_scenes = source_dir / _SCENES_SUBDIR
    if src_scenes.is_symlink():
        raise ValueError(f"refusing symlink directory: {src_scenes}")

    wanted: set[str] = set()
    copied = 0
    if src_scenes.is_dir():
        for entry in sorted(os.listdir(src_scenes)):
            if not _SCENE_RE.fullmatch(entry):
                continue
            src_file = src_scenes / entry
            data = _read_regular_nofollow(src_file)
            if data is None:
                continue
            _write_atomic_owned(dst_scenes / entry, data, uid, gid)
            wanted.add(entry)
            copied += 1

    # Remove stale scenes that were deleted or expired in the core.
    for existing in os.listdir(dst_scenes):
        if not _SCENE_RE.fullmatch(existing) or existing in wanted:
            continue
        stale = dst_scenes / existing
        try:
            if stat.S_ISREG(stale.lstat().st_mode):
                stale.unlink(missing_ok=True)
        except OSError:
            continue
    return copied


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Copy local simhouse scenes into the replay service state dir.")
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        sync_scenes(args.source, args.dest)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
