"""Synthetic-speech evaluation for household own-word hints (issue 29, step 1).

Measures two things with and without the listed words passed as STT hints:
  1. Miss rate on listed target words (sentences that actually contain them).
  2. False insertions of listed words (control sentences that contain none of them).

Uses only made-up or unusual words (no household member names). Synthesizes 16 kHz mono WAV
clips offline with macOS ``/usr/bin/say`` when available, or reads pre-generated clips from ``--clips-dir``.

Run outside the sandbox (Metal GPU or a running Wyoming STT server is needed for transcription):
    .venv/bin/python -m evals.own_words.run --backend mlx-whisper --model mlx-community/whisper-large-v3-turbo
    .venv/bin/python -m evals.own_words.run --backend wyoming --host 127.0.0.1 --port 10300
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from onmysayso_client.wyoming_client import WyomingTranscriber
from onmysayso_voice.stt_hints import hint_prompt

LISTED_WORDS: tuple[str, ...] = (
    "Pumpernickel",
    "conservatory",
    "Nocturnes in Fjord",
    "mezzanine",
    "sconce",
    "Kookaburra",
    "quokka",
    "axolotl",
    "Schopenhauer",
    "Bramblewood",
)

# Target sentences: each contains one or more listed words.
TARGET_CASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Feed Pumpernickel in the conservatory.", ("Pumpernickel", "conservatory")),
    ("Play the Nocturnes in Fjord playlist.", ("Nocturnes in Fjord",)),
    ("Turn on the mezzanine reading sconce.", ("mezzanine", "sconce")),
    ("Where is the Kookaburra harness?", ("Kookaburra",)),
    ("Put quokka biscuits on the shopping list.", ("quokka",)),
    ("Open the axolotl tank lid.", ("axolotl",)),
    ("Remind me about the Schopenhauer notes.", ("Schopenhauer",)),
    ("Call Professor Bramblewood tomorrow.", ("Bramblewood",)),
)

# Control sentences: contain NONE of LISTED_WORDS (checks hallucinated insertions).
CONTROL_CASES: tuple[str, ...] = (
    "Turn off the kitchen lamp.",
    "Set a timer for ten minutes.",
    "What is the weather tomorrow?",
    "Play some quiet jazz.",
    "Remind me to buy bread and milk.",
    "Pause the music in the living room.",
)

_TOKEN = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class Clip:
    id: str
    text: str
    expected: tuple[str, ...]  # empty for controls
    path: Path


@dataclass(frozen=True)
class Score:
    target_total: int
    target_missed: int
    target_missed_words: list[tuple[str, str]]
    control_total: int
    control_false_insertions: int
    control_inserted_words: list[tuple[str, str]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_total": self.target_total,
            "target_missed": self.target_missed,
            "target_error_rate": round(self.target_missed / self.target_total, 4) if self.target_total else 0.0,
            "target_missed_words": self.target_missed_words,
            "control_total": self.control_total,
            "control_false_insertions": self.control_false_insertions,
            "control_inserted_words": self.control_inserted_words,
        }


def _norm(text: str) -> str:
    return " ".join(_TOKEN.findall(text.lower().replace("\u2019", "'")))


def contains_word(transcript: str, word: str) -> bool:
    hay = f" {_norm(transcript)} "
    needle = f" {_norm(word)} "
    return needle in hay


def score_results(
    clips: list[Clip],
    transcripts: dict[str, str],
    listed: tuple[str, ...] = LISTED_WORDS,
) -> Score:
    target_total = 0
    missed: list[tuple[str, str]] = []
    control_total = 0
    inserted: list[tuple[str, str]] = []
    for clip in clips:
        heard = transcripts[clip.id]
        if clip.expected:
            for word in clip.expected:
                target_total += 1
                if not contains_word(heard, word):
                    missed.append((clip.id, word))
        else:
            control_total += 1
            for word in listed:
                if contains_word(heard, word):
                    inserted.append((clip.id, word))
    return Score(
        target_total=target_total,
        target_missed=len(missed),
        target_missed_words=missed,
        control_total=control_total,
        control_false_insertions=len(inserted),
        control_inserted_words=inserted,
    )


def synthesize_with_say(out_dir: Path, voice: str = "Daniel") -> list[Clip]:
    say = shutil.which("say")
    if say is None:
        raise RuntimeError("offline TTS 'say' is not installed on this machine")
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Clip] = []
    for idx, (text, expected) in enumerate(TARGET_CASES):
        path = out_dir / f"target_{idx:02d}.wav"
        subprocess.run(
            [say, "-v", voice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(path), text],
            check=True,
        )
        clips.append(Clip(f"target_{idx:02d}", text, expected, path))
    for idx, text in enumerate(CONTROL_CASES):
        path = out_dir / f"control_{idx:02d}.wav"
        subprocess.run(
            [say, "-v", voice, "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(path), text],
            check=True,
        )
        clips.append(Clip(f"control_{idx:02d}", text, (), path))
    return clips


def _load_pcm16(path: Path) -> bytes:
    data, sr = sf.read(str(path), dtype="int16")
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr} Hz")
    if data.ndim > 1:
        data = data[:, 0]
    if data.size == 0:
        raise ValueError(f"{path}: empty audio clip (offline TTS produced no samples)")
    return data.astype("<i2", copy=False).tobytes()


def run_mlx_whisper(clips: list[Clip], model: str, hints: tuple[str, ...]) -> dict[str, str]:
    import mlx_whisper  # type: ignore[import-not-found]

    prompt = hint_prompt(hints)
    out: dict[str, str] = {}
    for clip in clips:
        data, sr = sf.read(str(clip.path), dtype="float32")
        if sr != 16000 or data.size == 0:
            raise ValueError(f"{clip.path}: expected non-empty 16 kHz audio, got sr={sr} size={data.size}")
        if data.ndim > 1:
            data = data.mean(axis=1)
        res = mlx_whisper.transcribe(
            np.asarray(data, dtype=np.float32),
            path_or_hf_repo=model,
            language="en",
            initial_prompt=prompt,
        )
        out[clip.id] = str(res["text"]).strip()
    return out


async def run_wyoming(clips: list[Clip], host: str, port: int, language: str, hints: tuple[str, ...]) -> dict[str, str]:
    stt = WyomingTranscriber(host, port, language=language, terms=hints)
    out: dict[str, str] = {}
    for clip in clips:
        out[clip.id] = await stt.transcribe(_load_pcm16(clip.path))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Measure own-word STT hint recall and false insertions.")
    # Defaults (checked 2026-12-31 offline): mlx-whisper 0.4.3 (matches libs/onmysayso-voice/pyproject.toml
    # mlx>=0.4.3) and mlx-community/whisper-large-v3-turbo (already used in onmysayso_voice.emphasis) accept
    # per-request initial_prompt offline on Apple silicon, whereas wyoming-faster-whisper 3.13.0 and Cohere 2
    # ignore it. Upstream release dates could not be fetched online in this offline environment.
    ap.add_argument("--backend", choices=("mlx-whisper", "wyoming", "generate-only"), default="mlx-whisper")
    ap.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10300)
    ap.add_argument("--language", default="en")
    ap.add_argument("--voice", default="Daniel")
    ap.add_argument("--clips-dir", type=Path, default=None, help="Directory to write generated WAV clips (default: temp dir).")
    ap.add_argument("--json", action="store_true", help="Print JSON summary.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.clips_dir is not None:
        clips = synthesize_with_say(args.clips_dir, voice=args.voice)
        return _run(args, clips)
    with tempfile.TemporaryDirectory(prefix="own-words-eval-") as tmp:
        clips = synthesize_with_say(Path(tmp), voice=args.voice)
        return _run(args, clips)


def _run(args: argparse.Namespace, clips: list[Clip]) -> int:
    if args.backend == "generate-only":
        for c in clips:
            _load_pcm16(c.path)
        print(f"generated {len(clips)} non-empty 16 kHz clips")
        return 0
    if args.backend == "mlx-whisper":
        without = run_mlx_whisper(clips, args.model, ())
        with_hints = run_mlx_whisper(clips, args.model, LISTED_WORDS)
    else:
        without = asyncio.run(run_wyoming(clips, args.host, args.port, args.language, ()))
        with_hints = asyncio.run(run_wyoming(clips, args.host, args.port, args.language, LISTED_WORDS))
    report = {
        "backend": args.backend,
        "voice": args.voice,
        "listed_words": list(LISTED_WORDS),
        "without_hints": score_results(clips, without).as_dict(),
        "with_hints": score_results(clips, with_hints).as_dict(),
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        a, b = report["without_hints"], report["with_hints"]
        print(f"without hints: missed {a['target_missed']}/{a['target_total']} listed words; "
              f"false insertions on controls: {a['control_false_insertions']}/{a['control_total']}")
        print(f"with hints:    missed {b['target_missed']}/{b['target_total']} listed words; "
              f"false insertions on controls: {b['control_false_insertions']}/{b['control_total']}")
        if b["control_inserted_words"]:
            print(f"  inserted on controls: {b['control_inserted_words']}")
        if b["target_missed_words"]:
            print(f"  still missed: {b['target_missed_words']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
