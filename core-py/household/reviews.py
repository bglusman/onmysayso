"""Write consented game excerpts to a private local queue for separate review."""
from __future__ import annotations

import json
import os
import stat
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path


def review_sink(directory: str | None) -> Callable[[list[dict]], None] | None:
    if not directory:
        return None
    root = Path(directory)

    def save(exchanges: list[dict]) -> None:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("Review queue must be a private owned directory")
        if not exchanges:
            return
        fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"consent": "all-human-players-opted-in-to-cloud", "exchanges": exchanges}, stream, ensure_ascii=False)
            os.replace(temporary, root / (uuid.uuid4().hex + ".json"))
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    return save
