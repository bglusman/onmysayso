"""Compare turn-ending silence waits (0.6 / 0.9 / 1.2 s) through the production ``Segmenter``.

Default mode uses deterministic synthetic speech-and-pause audio only (no network, no model downloads,
no household audio). Each synthetic sentence is built from syllable-modulated voiced segments separated
by known silence pauses, then fed in 10 ms PCM chunks (matching LiveKit) into ``Segmenter(EnergyVad(), hang_ms=...)``.

Optional ``--wav-dir DIR`` evaluates external public 16 kHz mono 16-bit WAV clips (for example a public
corpus) by treating each file as one intended sentence and counting splits / added silence wait.

    uv run python -m evals.audio_loop.pause_eval [--waits 0.6 0.9 1.2] [--json]
    uv run python -m evals.audio_loop.pause_eval --wav-dir /path/to/public-wavs
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS, EnergyVad, Segmenter
from onmysayso_voice.transport.types import SAMPLE_RATE

DEFAULT_WAITS_S: tuple[float, ...] = (0.6, 0.9, 1.2)
CHUNK_BYTES = SAMPLE_RATE * 10 // 1000 * 2  # 10 ms chunks, matching LiveKitTransport


@dataclass(frozen=True)
class SyntheticSentence:
    """One made-up sentence described as alternating speech bursts (ms) and internal pauses (ms)."""

    name: str
    category: str
    clauses_ms: tuple[int, ...]
    pauses_ms: tuple[int, ...]  # len == len(clauses_ms) - 1
    tail_ms: int = 1800
    lead_ms: int = 240
    pitch_hz: float = 165.0
    amplitude: float = 0.18


def default_corpus() -> list[SyntheticSentence]:
    """Deterministic set of 64 made-up sentences spanning fluent speech through very long thinking pauses."""
    items: list[SyntheticSentence] = []
    # Fluent speech: ordinary word/breath gaps well under 0.6 s (never split at 0.6/0.9/1.2 s).
    for i, pause in enumerate((120, 150, 180, 210, 120, 150, 180, 210, 150, 180, 210, 240)):
        items.append(SyntheticSentence(f"fluent_{i + 1:02d}", "fluent_120_240ms", (900 + i * 60, 750 + i * 40), (pause,), pitch_hz=135.0 + i * 7))
    # Mid-sentence hesitation just below the 0.6 s baseline.
    for i, pause in enumerate((360, 390, 420, 450, 480, 510, 540, 390, 450, 510, 540, 420)):
        items.append(SyntheticSentence(f"hesit_{i + 1:02d}", "hesitation_360_540ms", (840 + i * 45, 720 + i * 35), (pause,), pitch_hz=140.0 + i * 6))
    # Thinking pauses that 0.6 s cuts off, saved by 0.9 s and 1.2 s.
    for i, pause in enumerate((600, 630, 660, 690, 720, 750, 780, 810, 840, 660, 750, 840)):
        items.append(SyntheticSentence(f"think_{i + 1:02d}", "thinking_600_840ms", (960 + i * 30, 780 + i * 30), (pause,), pitch_hz=150.0 + i * 5))
    # Longer searching-for-a-word pauses cut off by 0.6 s and 0.9 s, saved by 1.2 s.
    for i, pause in enumerate((900, 930, 960, 990, 1020, 1050, 1080, 1110, 1140, 930, 1020, 1140)):
        items.append(SyntheticSentence(f"long_{i + 1:02d}", "long_900_1140ms", (1020 + i * 30, 840 + i * 30), (pause,), pitch_hz=130.0 + i * 8))
    # Very long pauses cut off even at 1.2 s (shows the upper bound of waiting).
    for i, pause in enumerate((1200, 1260, 1320, 1380, 1440, 1230, 1350, 1470)):
        items.append(SyntheticSentence(f"vlong_{i + 1:02d}", "very_long_1200_1470ms", (900 + i * 40, 780 + i * 30), (pause,), pitch_hz=160.0 + i * 6))
    # Multi-pause requests (two internal pauses, e.g. listing items or setting a labelled timer).
    pairs = ((660, 420), (450, 720), (750, 960), (930, 630), (630, 690), (960, 1020), (420, 1260), (780, 780))
    for i, (p1, p2) in enumerate(pairs):
        items.append(SyntheticSentence(f"multi_{i + 1:02d}", "multi_pause", (720, 660, 780), (p1, p2), pitch_hz=145.0 + i * 7))
    return items


def _voiced_clause(duration_ms: int, pitch_hz: float, amplitude: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic speech-like burst: harmonics modulated at a ~4 Hz syllable rate with soft fade edges."""
    n = max(1, int(SAMPLE_RATE * duration_ms / 1000))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    carrier = (
        0.55 * np.sin(2.0 * math.pi * pitch_hz * t)
        + 0.30 * np.sin(2.0 * math.pi * (2.0 * pitch_hz) * t)
        + 0.15 * np.sin(2.0 * math.pi * (3.0 * pitch_hz) * t)
    )
    # Keep syllable troughs clearly above EnergyVad RMS threshold (500 / 32768 ≈ 0.015) so only true pauses are quiet.
    syllables = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    fade = min(n // 2, int(SAMPLE_RATE * 0.015))
    env = np.ones(n, dtype=np.float64)
    if fade > 0:
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
    noise = rng.normal(0.0, 0.002, n)
    return np.clip((carrier * syllables * env * amplitude) + noise, -1.0, 1.0)


def synthesize(item: SyntheticSentence, *, seed: int = 0) -> bytes:
    """Render ``item`` as 16 kHz mono signed 16-bit PCM with a quiet room floor."""
    if len(item.pauses_ms) != len(item.clauses_ms) - 1:
        raise ValueError(f"{item.name}: expected {len(item.clauses_ms) - 1} pauses, got {len(item.pauses_ms)}")
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = [rng.normal(0.0, 0.001, int(SAMPLE_RATE * item.lead_ms / 1000))]
    for idx, dur_ms in enumerate(item.clauses_ms):
        parts.append(_voiced_clause(dur_ms, item.pitch_hz, item.amplitude, rng))
        if idx < len(item.pauses_ms):
            parts.append(rng.normal(0.0, 0.001, int(SAMPLE_RATE * item.pauses_ms[idx] / 1000)))
    parts.append(rng.normal(0.0, 0.001, int(SAMPLE_RATE * item.tail_ms / 1000)))
    samples = np.concatenate(parts)
    return np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def run_segmenter(pcm: bytes, hang_ms: int) -> tuple[list[bytes], list[int]]:
    """Run ``pcm`` through the production ``Segmenter`` in 10 ms chunks; return ``(utterances, end_silence_ms)``."""
    seg = Segmenter(EnergyVad(), hang_ms=hang_ms)
    utts: list[bytes] = []
    silences: list[int] = []
    # Let the detector end the last utterance even if the clip ends mid-frame.
    # Otherwise flush() reports the clip's remaining silence instead of the wait.
    end = len(pcm) + (hang_ms // FRAME_MS + 1) * FRAME_BYTES
    for i in range(0, end, CHUNK_BYTES):
        done = seg.push(pcm[i:i + CHUNK_BYTES].ljust(CHUNK_BYTES, b"\0"))
        if done:
            utts.extend(done)
            silences.extend(seg.end_silence_ms)
    if (tail := seg.flush()) is not None:
        utts.append(tail)
        silences.extend(seg.end_silence_ms)
    return utts, silences


def _load_wav_dir(wav_dir: Path) -> list[tuple[str, str, bytes, int]]:
    out: list[tuple[str, str, bytes, int]] = []
    for path in sorted(wav_dir.rglob("*.wav")):
        with wave.open(str(path), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                continue
            pcm = w.readframes(w.getnframes())
        out.append((path.stem, "wav", pcm, 1))
    return out


def evaluate_clips(
    clips: list[tuple[str, str, bytes, int]],
    waits_s: tuple[float, ...] = DEFAULT_WAITS_S,
) -> dict[str, Any]:
    """Evaluate ``(name, category, pcm, expected_min_utterances)`` clips across ``waits_s``."""
    if not waits_s:
        raise ValueError("waits_s must not be empty")
    baseline_ms = round(min(waits_s) * 1000)
    categories = sorted({cat for _, cat, _, _ in clips})
    results: dict[str, Any] = {}
    for wait_s in waits_s:
        hang_ms = round(wait_s * 1000)
        effective_ms = (hang_ms // FRAME_MS) * FRAME_MS
        cut_off = 0
        total_utts = 0
        dropped_pieces = 0
        uncut_waits: list[int] = []
        per_cat: dict[str, dict[str, Any]] = {c: {"sentences": 0, "cut_off": 0, "utterances": 0} for c in categories}
        for _name, cat, pcm, expected in clips:
            utts, sils = run_segmenter(pcm, hang_ms)
            is_cut = len(utts) > 1 or len(utts) < expected
            per_cat[cat]["sentences"] += 1
            per_cat[cat]["utterances"] += len(utts)
            total_utts += len(utts)
            if is_cut:
                cut_off += 1
                per_cat[cat]["cut_off"] += 1
                if len(utts) < expected:
                    dropped_pieces += expected - len(utts)
            elif sils:
                uncut_waits.append(sils[-1])
        results[f"{wait_s:.1f}s"] = {
            "wait_s": wait_s,
            "hang_ms": hang_ms,
            "effective_hang_ms": effective_ms,
            "sentences": len(clips),
            "cut_off_sentences": cut_off,
            "cut_off_pct": round(100.0 * cut_off / len(clips), 1) if clips else 0.0,
            "total_utterances": total_utts,
            "dropped_pieces": dropped_pieces,
            "added_wait_ms": effective_ms - ((baseline_ms // FRAME_MS) * FRAME_MS),
            "mean_uncut_end_silence_ms": round(statistics.mean(uncut_waits), 1) if uncut_waits else 0.0,
            "by_category": per_cat,
        }
    return {
        "source": "wav" if clips and all(c[1] == "wav" for c in clips) else "synthetic",
        "sentences": len(clips),
        "waits_s": list(waits_s),
        "results": results,
        "note": (
            "Synthetic audio uses EnergyVad with clean room floor and known pause bands; "
            "it cannot measure real room reverb, Silero VAD probabilities on soft trailing consonants, "
            "or a real household's pause distribution."
        ),
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"Pause wait evaluation ({report['source']}, {report['sentences']} sentences, Segmenter + EnergyVad)",
        "",
        f"{'Wait':>6}  {'Effective':>9}  {'Cut-off':>14}  {'Utterances':>10}  {'Added wait':>10}  {'Mean end wait':>13}",
    ]
    for key, row in report["results"].items():
        cut = f"{row['cut_off_sentences']}/{row['sentences']} ({row['cut_off_pct']:.1f}%)"
        lines.append(
            f"{key:>6}  {row['effective_hang_ms']:>7} ms  {cut:>14}  {row['total_utterances']:>10}  "
            f"+{row['added_wait_ms']:>6} ms  {row['mean_uncut_end_silence_ms']:>10.1f} ms"
        )
    cats = sorted({c for row in report["results"].values() for c in row["by_category"]})
    if len(cats) > 1:
        lines.append("")
        header = f"{'Category':<24}  " + "  ".join(f"{k:>10}" for k in report["results"])
        lines.append(header)
        for cat in cats:
            cells = [f"{row['by_category'][cat]['cut_off']}/{row['by_category'][cat]['sentences']}" for row in report["results"].values()]
            lines.append(f"{cat:<24}  " + "  ".join(f"{cell:>10}" for cell in cells))
    lines.append("")
    lines.append(f"Note: {report['note']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--waits", type=float, nargs="+", default=list(DEFAULT_WAITS_S))
    parser.add_argument("--wav-dir", type=Path, default=None, help="Optional folder of public 16 kHz mono WAVs")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()
    if args.wav_dir is not None:
        clips = _load_wav_dir(args.wav_dir)
    else:
        clips = [(s.name, s.category, synthesize(s, seed=idx), 1) for idx, s in enumerate(default_corpus())]
    report = evaluate_clips(clips, tuple(args.waits))
    print(json.dumps(report, indent=2) if args.json else format_report(report))


if __name__ == "__main__":
    main()
