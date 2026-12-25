"""Export consenting adults' real voice profiles from a private labelled clip set.

Input follows real_eval.py. The first N seconds per adult enroll the profile.
Remaining clips and guest clips stay held out. No audio or names are printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from real_eval import SR, clips, load_roles, split_enrol

from onmysayso_voice.speakerid.embedders import MODELS, load_embedder
from onmysayso_voice.speakerid.policy import ProfileStore, Role, assert_outside_git


def enroll(root: Path, embed, seconds: float) -> tuple[ProfileStore, dict[str, int]]:
    if seconds <= 0:
        raise ValueError("enrollment duration must be positive")
    roles = load_roles(root)
    store = ProfileStore()
    held = {"adult_clips": 0, "guest_clips": 0}
    for label, role in roles.items():
        if role not in ("adult", "guest"):
            continue
        if Path(label).name != label or label in (".", ".."):
            raise ValueError("invalid speaker label")
        audio = clips(root / label)
        if role == "guest":
            held["guest_clips"] += len(audio)
            continue
        training, test = split_enrol(audio, seconds)
        if sum(len(c) for c in training) / SR < seconds or not test:
            raise ValueError("each adult needs enough enrollment audio and separate held-out clips")
        store.enroll(label, Role.ADULT, [embed(c) for c in training])
        held["adult_clips"] += len(test)
    if not store.roles:
        raise ValueError("no adult recordings")
    return store, held


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--consent-confirmed", action="store_true", help="all adults agreed to voice enrollment")
    args = parser.parse_args()
    if not args.consent_confirmed:
        parser.error("confirm adult consent before enrollment")
    output = assert_outside_git(args.output)
    if output.suffix != ".npz" or output.exists():
        parser.error("output must be a new .npz file outside Git")
    if not output.parent.is_dir() or output.parent.stat().st_mode & 0o077:
        parser.error("output parent must be an existing private directory")
    store, held = enroll(args.root.expanduser(), load_embedder(args.model), args.seconds)
    # Publish an owner-only file without overwriting an existing enrollment.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "profiles.npz"
        store.save(staged)
        staged.chmod(0o600)
        os.link(staged, output)
    print(json.dumps({"enrolled_adults": len(store.roles), "held_out": held}))


if __name__ == "__main__":
    main()
