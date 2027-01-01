"""Clone each person's voice locally from a few seconds of their audio and generate synthetic clips, for the
"does synthetic enrolment predict real" experiment (real_eval.py --enroll-root).

Local models only (mlx-audio: Chatterbox Turbo by default, no transcript needed; Qwen3 Base needs the exact
transcript of the reference via --ref-text). The reference, the clones and the output stay under OUT (outside the
repo); delete OUT when the experiment is done.

    ~/onmysayso-data/venv-speech/bin/python scripts/voice_id/clone_synth.py ROOT OUT [--ref-seconds 10] [--n 40]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).parent))
from family import utterances
from real_eval import SR, clips, load_roles

from onmysayso_voice.speakerid.policy import assert_outside_git

ENGINES = {"chatterbox": "mlx-community/chatterbox-turbo-4bit", "qwen3": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--engine", choices=list(ENGINES), default="chatterbox")
    ap.add_argument("--ref-seconds", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--ref-text", help="exact transcript of the reference (qwen3 only)")
    ap.add_argument("--roles", default="child,teen", help="which roles to clone (comma list)")
    a = ap.parse_args()
    a.out = assert_outside_git(a.out)  # cloned child voices must never land in a checkout
    if a.engine == "qwen3" and not a.ref_text:
        raise SystemExit("qwen3 clones only with the exact transcript of the reference (--ref-text)")
    from mlx_audio.tts.utils import load_model  # pyright: ignore[reportMissingImports] - optional runtime package

    m = load_model(ENGINES[a.engine])
    sr = int(getattr(m, "sample_rate", 24000))
    want = set(a.roles.split(","))
    for label, role in load_roles(a.root).items():
        if role not in want:
            continue
        ref, tot = [], 0.0
        for c in clips(a.root / label):
            ref.append(c)
            tot += len(c) / SR
            if tot >= a.ref_seconds:
                break
        d = a.out / label
        d.mkdir(parents=True, exist_ok=True)
        refp = a.out / f"{label}.ref.wav"
        sf.write(refp, soxr.resample(np.concatenate(ref), SR, sr), sr)
        for i, text in enumerate(utterances(a.n, seed=77)):
            kw = {"ref_audio": str(refp), "text": text}
            if a.engine == "qwen3":
                kw |= {"ref_text": a.ref_text, "lang_code": "en"}
            audio = np.concatenate([np.asarray(r.audio, dtype=np.float32) for r in m.generate(**kw)])
            sf.write(d / f"{i:03d}.wav", soxr.resample(audio, sr, SR), SR)
        print(f"cloned {label} ({role}): {a.n} clips from {tot:.0f}s reference")


if __name__ == "__main__":
    main()
