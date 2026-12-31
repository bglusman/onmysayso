"""Fail if a tracked file is audio outside the synthetic-fixture dirs, or is named like an owner clip.

Recordings of people live outside the repo (never committed). File names of recordings can contain a home
address, so this check matches generic shapes (street address, apartment number, owner-clips dir), never the
address itself.

    python -m checks.forbidden_files            # tracked files (git ls-files)
    python -m checks.forbidden_files PATH ...   # explicit paths (tests, pre-commit)
"""

from __future__ import annotations

import re
import subprocess
import sys

AUDIO = re.compile(r"\.(wav|flac|ogg|oga|mp3|m4a|m4b|m4r|opus|aac|aiff?|caf|amr|wma|wmv|mka|pcm|webm|weba|mp4|mov|3gp|snd|ape|wv|mpga|mp2|ac3|avi|mkv)$", re.I)
# Synthetic (TTS-rendered) fixtures only. Adding a dir here is a decision for the maintainer.
AUDIO_ALLOWED_DIRS = ("apps/ptt-demo/src/ptt_demo/clips/",)
OWNER_NAME = [
    re.compile(r"(^|/)owner[-_]?clips?/", re.I),
    re.compile(r"\bapt[ ._-]?\d", re.I),
    re.compile(r"\d{2,6}[ ._-]?[a-z]+[ ._-]?(st|street|ave|avenue|rd|road|blvd|ln|lane|dr|drive|ct|court|pl|place"
               r"|ter|terrace|pkwy|hwy|way)\b", re.I),
]


def violations(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if AUDIO.search(p) and not p.startswith(AUDIO_ALLOWED_DIRS):
            out.append(f"{p}: audio outside {AUDIO_ALLOWED_DIRS}")
        if any(rx.search(p) for rx in OWNER_NAME):
            out.append(f"{p}: looks like an owner clip or an address in a file name")
    return out


def main(argv: list[str]) -> int:
    paths = argv or subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    bad = violations(paths)
    for b in bad:
        print(b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
