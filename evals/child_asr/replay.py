"""Offline, paired child-speech replay against a Wyoming STT endpoint.

The JSON manifest is a list of {"audio": "/private/path.wav", "reference": "heard words"}.
Keep manifests and recordings outside the repository. This script does not change live audio.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from time import perf_counter

import librosa  # pyright: ignore[reportMissingImports] - optional eval-only dependency
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from livekit_agent.wyoming_stt import WyomingSTT

RATE = 16_000
VARIANTS = ("original", "pitch_down_2", "pitch_down_4", "slow_10", "resample_down_10")


def edit_distance(reference: list[str], prediction: list[str]) -> int:
    row = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, actual in enumerate(prediction, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())


def audio_variants(path: Path) -> dict[str, bytes]:
    path = path.expanduser().resolve(strict=True)
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if sample_rate != RATE:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=RATE)
    variants = {
        "original": mono,
        "pitch_down_2": librosa.effects.pitch_shift(mono, sr=RATE, n_steps=-2),
        "pitch_down_4": librosa.effects.pitch_shift(mono, sr=RATE, n_steps=-4),
        "slow_10": librosa.effects.time_stretch(mono, rate=0.9),
        # Ordinary resampling moves pitch, formants and tempo together.
        "resample_down_10": resample_poly(mono, 10, 9),
    }
    return {name: (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            for name, audio in variants.items()}


async def replay(manifest: list[dict[str, str]], host: str, port: int) -> list[dict]:
    stt = WyomingSTT(host, port)
    results = []
    for index, item in enumerate(manifest):
        audio = Path(item["audio"])
        reference = item["reference"]
        transform_start = perf_counter()
        variants = await asyncio.to_thread(audio_variants, audio)
        transform_seconds = perf_counter() - transform_start
        for name in VARIANTS:
            started = perf_counter()
            transcript = await stt.transcribe(variants[name])
            stt_seconds = perf_counter() - started
            ref_words, got_words = words(reference), words(transcript)
            results.append({
                "clip": index, "variant": name, "reference": reference, "transcript": transcript,
                "word_errors": edit_distance(ref_words, got_words), "reference_words": len(ref_words),
                "character_errors": edit_distance(list("".join(ref_words)), list("".join(got_words))),
                "reference_characters": len("".join(ref_words)),
                "audio_seconds": round(len(variants[name]) / (RATE * 2), 3),
                "stt_seconds": round(stt_seconds, 3),
                "all_transforms_seconds": round(transform_seconds, 3),
            })
    return results


def summarize(results: list[dict]) -> dict[str, dict[str, float | int]]:
    summary = {}
    for name in VARIANTS:
        rows = [row for row in results if row["variant"] == name]
        word_errors = sum(row["word_errors"] for row in rows)
        words_total = sum(row["reference_words"] for row in rows)
        char_errors = sum(row["character_errors"] for row in rows)
        chars_total = sum(row["reference_characters"] for row in rows)
        times = sorted(row["stt_seconds"] for row in rows)
        summary[name] = {
            "clips": len(rows), "wer": round(word_errors / words_total, 3) if words_total else 0,
            "cer": round(char_errors / chars_total, 3) if chars_total else 0,
            "stt_median_seconds": times[len(times) // 2] if times else 0,
        }
    return summary


def private_json(path: Path, value: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--output", type=Path, help="private JSON details; file must not exist")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    if args.manifest.resolve().is_relative_to(repository) or (
        args.output and args.output.resolve().is_relative_to(repository)
    ):
        parser.error("manifest and detailed results must stay outside the repository")
    manifest = json.loads(args.manifest.read_text())
    if not isinstance(manifest, list) or not manifest or any(
        not isinstance(row, dict) or not isinstance(row.get("audio"), str)
        or not isinstance(row.get("reference"), str) for row in manifest
    ):
        parser.error("manifest must be a nonempty list of audio/reference objects")
    results = asyncio.run(replay(manifest, args.host, args.port))
    summary = summarize(results)
    if args.output:
        private_json(args.output, {"summary": summary, "results": results})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
