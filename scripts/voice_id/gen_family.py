"""Generate the synthetic family with local TTS only (Qwen3-TTS VoiceDesign -> Base clone; mlx-audio).

Run with ~/onmysayso-data/venv-speech/bin/python. Stage 1 designs one reference clip per speaker; stage 2 clones it for
every utterance (consistent identity). Output: RUN/clean/<spk>/<spk>_<nnn>_<split>.wav (16 kHz mono) + manifest.jsonl.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).parent))
from family import REF_TEXT, RUN, SPEAKERS, SR, utterances

DESIGN = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit"
BASE = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit"
COUNTS = {"enroll": 50, "test": 80}  # per family speaker; guest gets enroll too (unused); tv gets 20 total
TV_N = 20


def _gen(model, **kw) -> np.ndarray:
    chunks = [np.asarray(r.audio, dtype=np.float32) for r in model.generate(**kw)]
    return np.concatenate(chunks)


def main(stage: str) -> None:
    from mlx_audio.tts.utils import load_model  # pyright: ignore[reportMissingImports] - optional runtime package

    if stage == "design":
        m = load_model(DESIGN)
        sr = int(m.sample_rate)
        for name, (_, desc) in SPEAKERS.items():
            t0 = time.time()
            a = _gen(m, text=REF_TEXT, instruct=desc, lang_code="en")
            sf.write(RUN / "refs" / f"{name}.wav", soxr.resample(a, sr, SR), SR)
            print(name, f"{len(a)/sr:.1f}s audio in {time.time()-t0:.1f}s", flush=True)
        return
    m = load_model(BASE)
    sr = int(m.sample_rate)
    man = (RUN / "manifest.jsonl").open("a")
    for si, name in enumerate(SPEAKERS):
        role = SPEAKERS[name][0]
        ref = str(RUN / "refs" / f"{name}.wav")
        plan = [("tv", TV_N)] if role == "tv" else [("enroll", COUNTS["enroll"]), ("test", COUNTS["test"])]
        d = RUN / "clean" / name
        d.mkdir(parents=True, exist_ok=True)
        for split, n in plan:
            for i, text in enumerate(utterances(n, seed=1000 * si + (1 if split == "test" else 0))):
                p = d / f"{name}_{split}_{i:03d}.wav"
                if p.exists():
                    continue
                t0 = time.time()
                a = _gen(m, text=text, ref_audio=ref, ref_text=REF_TEXT, lang_code="en")
                x = soxr.resample(a, sr, SR)
                sf.write(p, x, SR)
                man.write(json.dumps({"spk": name, "role": role, "split": split, "i": i, "text": text,
                                      "dur": len(x) / SR, "file": str(p)}) + "\n")
                man.flush()
                print(name, split, i, f"{len(x)/SR:.2f}s gen {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
