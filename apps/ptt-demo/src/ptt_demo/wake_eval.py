"""Files-only wake-word evaluation for --hands-free (no mic, nothing played aloud).

    ~/onmysayso-data/venv-speech/bin/python -m ptt_demo.wake_eval gen       # TTS wake + near-miss phrases
    ~/onmysayso-data/venv-speech/bin/python -m ptt_demo.wake_eval run [--sweep]

Positives: your own wake clips (ids only, never file names) and Kokoro-ONNX wake phrases in several voices.
Negatives: TTS conversation clips, STT-harness noise/silence clips, near-miss TTS phrases, Expresso and
speechocean762 speech already on disk. Reports hit rate, false triggers per hour and the KWS real-time cost.
All audio stays under ~/onmysayso-data; only numbers are printed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SR = 16000
HA = Path.home() / "onmysayso-data"
OUT = HA / "runs" / "wake"
OWNER = HA / "owner-clips"
OWNER_WAKE = ("clip-01", "clip-02", "clip-03")  # clips that open with "Librarian"
VOICES = ("af_heart", "af_bella", "af_nicole", "am_adam", "am_michael", "am_eric", "bf_emma", "bm_george")
WAKE_TEXT = ("Librarian, set a timer for five minutes.", "Hey Librarian, what's the weather today?",
             "Librarian, turn on the office light.", "Librarian, find me a recipe for soup.",
             "Librarian. How long is left on the timer?")
NEAR_TEXT = ("Let's go to the library this afternoon.", "The librarians were very helpful.",
             "Adrian, can you set the table?", "She is a vegetarian, I think.",
             "He moved to Liberia last year.", "The library and the barbarian.")
FRAME = 512


def _load(p: Path) -> np.ndarray:
    import soundfile as sf
    import soxr
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    return soxr.resample(x, sr, SR) if sr != SR else x


def gen() -> None:
    import soundfile as sf
    import soxr
    try:
        from kokoro_onnx import Kokoro  # pyright: ignore[reportMissingImports] - optional eval-only dependency
    except ImportError as exc:
        raise ImportError("kokoro-onnx is required for wake_eval.gen; install it separately") from exc
    v = HA / "vendor" / "kokoro-onnx"
    k = Kokoro(str(v / "kokoro-v1.0.onnx"), str(v / "voices-v1.0.bin"))
    for kind, texts in (("pos", WAKE_TEXT), ("near", NEAR_TEXT)):
        d = OUT / f"tts_{kind}"
        d.mkdir(parents=True, exist_ok=True)
        for vo in VOICES:
            for i, t in enumerate(texts):
                x, sr = k.create(t, voice=vo, speed=1.0, lang="en-gb" if vo[0] == "b" else "en-us")
                sf.write(d / f"{vo}_{i}.wav", soxr.resample(x, sr, SR), SR)
    print("generated", len(VOICES) * (len(WAKE_TEXT) + len(NEAR_TEXT)), "clips under", OUT)


def sets() -> dict[str, list[Path]]:
    ids = json.loads((OWNER / "ids.json").read_text())
    r = HA / "runs"
    so = sorted((HA / "vendor/speechocean762/speechocean762/WAVE").rglob("*.WAV"))
    return {
        "pos_owner": [OWNER / f"{ids[o]}.wav" for o in OWNER_WAKE],
        "pos_tts": sorted((OUT / "tts_pos").glob("*.wav")),
        "neg_near_tts": sorted((OUT / "tts_near").glob("*.wav")),
        "neg_tts_conv": sorted((r / "stt_roles/clips").glob("*.wav")) + sorted((r / "tts-listen").glob("*.wav")),
        "neg_noise": sorted((r / "gemini_eval/clips").glob("*.wav")),
        "neg_expresso": sorted((HA / "corpora/expresso/audio").glob("*.wav")),
        "neg_speechocean": so,
    }


def stream(det, x: np.ndarray) -> tuple[int, float]:
    """-> (triggers, seconds of CPU in the detector)."""
    det.reset()
    x = np.concatenate([np.zeros(SR // 4, np.float32), x, np.zeros(SR // 2, np.float32)])
    n, cpu = 0, 0.0
    for i in range(0, len(x), FRAME):
        t = time.process_time()
        n += det.feed(x[i:i + FRAME])
        cpu += time.process_time() - t
    return n, cpu


def run(score: float, threshold: float, groups: dict[str, list[Path]], cache: dict[Path, np.ndarray],
        confirm=None) -> dict:
    """confirm: optional STT callable; a trigger then only counts if match_wake() accepts the transcript."""
    from onmysayso_voice.wakeword import KwsWake
    from onmysayso_voice.wake import match_wake
    det = KwsWake(score=score, threshold=threshold)
    out: dict = {"score": score, "threshold": threshold}
    cpu = audio_s = 0.0
    for g, paths in groups.items():
        trig = hits = 0
        dur = 0.0
        for p in paths:
            x = cache.setdefault(p, _load(p))
            n, c = stream(det, x)
            cpu += c
            audio_s += len(x) / SR
            dur += len(x) / SR
            if n and confirm is not None and match_wake(confirm(x)[0] or "") is None:
                n = 0  # second stage rejected it
            trig += n
            hits += n > 0
        if g.startswith("pos"):
            out[g] = f"{hits}/{len(paths)}"
        else:
            out[g] = {"triggers": trig, "clips": len(paths), "hours": round(dur / 3600, 3),
                      "fa_per_h": round(trig / (dur / 3600), 2) if dur else None}
    neg = [v for k, v in out.items() if k.startswith("neg") and k != "neg_near_tts"]
    tot_t, tot_h = sum(v["triggers"] for v in neg), sum(v["hours"] for v in neg)
    out["fa_per_h_all_speech_noise"] = round(tot_t / tot_h, 2) if tot_h else None
    out["kws_cpu_rtf"] = round(cpu / audio_s, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "run"])
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--score", type=float, default=2.0)
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--confirm", action="store_true", help="two-stage: Qwen3-ASR + match_wake on each trigger")
    a = ap.parse_args()
    if a.cmd == "gen":
        return gen()
    groups, cache = sets(), {}
    grid = [(1.5, 0.25), (2.0, 0.2), (2.0, 0.15), (2.5, 0.1), (3.0, 0.05)] if a.sweep else [(a.score, a.threshold)]
    OUT.mkdir(parents=True, exist_ok=True)
    confirm = None
    if a.confirm:
        from ptt_demo.backends import make_local_stt
        confirm = make_local_stt("1.7b")
    for s, t in grid:
        r = run(s, t, groups, cache, confirm)
        r["two_stage"] = bool(confirm)
        print(json.dumps(r), flush=True)
        with (OUT / "results.jsonl").open("a") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **r}) + "\n")


if __name__ == "__main__":
    main()
