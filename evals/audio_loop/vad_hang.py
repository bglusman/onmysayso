"""Silence-hang comparison (default 600 ms against 400 ms) on consented call recordings: counts only.

Reads the microphone tracks listed in each call's ``events.jsonl`` (the capture ``ONMYSAYSO_RAW_AUDIO_DIR`` writes for a
single consenting adult) and cuts them with the production segmenter (``EnergyVad``, ``Segmenter``) at each hang. Prints
numbers: how many utterances each hang makes, how many pauses inside a 600 ms-hang utterance a 400 ms hang would split, how
many fragments the shorter hang leaves too short to keep, and the endpoint time it saves. No audio, file name, account
or transcript is printed or written; nothing leaves the machine it runs on. Run it where the recordings are.

    uv run python -m evals.audio_loop.vad_hang --audio-root DIR [--hangs 600 400]
"""

from __future__ import annotations

import argparse
import json
import statistics
import wave
from pathlib import Path
from typing import Any

from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS, EnergyVad, Segmenter
from onmysayso_voice.transport.types import SAMPLE_RATE

MIN_MS = 240  # the Segmenter default: shorter speech is dropped


def mic_tracks(root: Path) -> list[Path]:
    """The microphone WAVs of every call under ``root`` (never the reply tracks)."""
    out = []
    for events in sorted(root.glob("*/events.jsonl")):
        for line in events.read_text().splitlines():
            event = json.loads(line)
            name = event.get("file", "")
            if event.get("event") == "microphone_start" and name and Path(name).name == name and (events.parent / name).is_file():
                out.append(events.parent / name)
    return out


def read_pcm(path: Path) -> bytes | None:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            return None
        return w.readframes(w.getnframes())


def speech_labels(pcm: bytes, vad: EnergyVad) -> list[bool]:
    n = len(pcm) // FRAME_BYTES
    return [vad.is_speech(pcm[i * FRAME_BYTES:(i + 1) * FRAME_BYTES]) for i in range(n)]


def internal_gaps(labels: list[bool]) -> list[int]:
    """Lengths (frames) of the silences that sit between two speech frames."""
    gaps, run, seen = [], 0, False
    for speech in labels:
        if speech:
            if seen and run:
                gaps.append(run)
            run, seen = 0, True
        else:
            run += 1
    return gaps


def segment(pcm: bytes, hang_ms: int) -> tuple[int, list[int]]:
    """Utterances the production segmenter makes at ``hang_ms``, fed in the 10 ms frames LiveKit delivers; and their speech ms."""
    seg, count, speech = Segmenter(EnergyVad(), hang_ms=hang_ms), 0, []
    step = SAMPLE_RATE * 10 // 1000 * 2
    for i in range(0, len(pcm), step):
        count += len(seg.push(pcm[i:i + step]))
        speech.extend(seg.finished_speech_ms)
    if seg.flush() is not None:
        count += 1
    return count, speech


def analyse(tracks: list[bytes], hangs: tuple[int, ...]) -> dict[str, Any]:
    long_h, short_h = max(hangs), min(hangs)
    hang_frames = {h: h // FRAME_MS for h in hangs}
    out: dict[str, Any] = {"tracks": len(tracks), "audio_s": 0.0, "speech_s": 0.0, "hangs_ms": list(hangs), "per_hang": {}}
    gaps_all: list[int] = []
    for pcm in tracks:
        labels = speech_labels(pcm, EnergyVad())
        out["audio_s"] += len(labels) * FRAME_MS / 1000
        out["speech_s"] += sum(labels) * FRAME_MS / 1000
        gaps_all.extend(internal_gaps(labels))
    for h in hangs:
        counts, speech = 0, []
        for pcm in tracks:
            n, s = segment(pcm, h)
            counts += n
            speech.extend(s)
        out["per_hang"][str(h)] = {"utterances": counts, "median_speech_ms": round(statistics.median(speech)) if speech else 0,
                                   "speech_kept_s": round(sum(speech) / 1000, 1), "endpoint_silence_ms": hang_frames[h] * FRAME_MS}
    lo, hi = hang_frames[short_h], hang_frames[long_h]
    splits = [g for g in gaps_all if lo <= g < hi]
    out["pauses_between_speech"] = {
        "under_200_ms": sum(1 for g in gaps_all if g * FRAME_MS < 200),
        "200_to_400_ms": sum(1 for g in gaps_all if 200 <= g * FRAME_MS < 400),
        "400_to_600_ms": sum(1 for g in gaps_all if 400 <= g * FRAME_MS < 600),
        "600_ms_or_more": sum(1 for g in gaps_all if g * FRAME_MS >= 600),
        "split_by_short_hang_only": len(splits)}
    n_long, n_short = out["per_hang"][str(long_h)]["utterances"], out["per_hang"][str(short_h)]["utterances"]
    out["extra_utterances_with_short_hang"] = n_short - n_long
    # A split whose piece is under the segmenter's 240 ms minimum is not a new utterance: that speech is dropped.
    out["splits_whose_piece_is_dropped"] = len(splits) - (n_short - n_long)
    out["speech_lost_with_short_hang_s"] = round(out["per_hang"][str(long_h)]["speech_kept_s"] - out["per_hang"][str(short_h)]["speech_kept_s"], 1)
    out["share_extra_percent"] = round(100 * (n_short - n_long) / n_long, 1) if n_long else 0.0
    out["endpoint_time_saved_ms"] = (hi - lo) * FRAME_MS
    out["against_longest"] = {  # every shorter hang against the longest one: what it costs and what it saves
        str(h): {"extra_utterances": out["per_hang"][str(h)]["utterances"] - n_long,
                 "pauses_split": sum(1 for g in gaps_all if hang_frames[h] <= g < hi),
                 "speech_lost_s": round(out["per_hang"][str(long_h)]["speech_kept_s"] - out["per_hang"][str(h)]["speech_kept_s"], 1),
                 "endpoint_time_saved_ms": (hi - hang_frames[h]) * FRAME_MS} for h in hangs if h != long_h}
    out["audio_s"], out["speech_s"] = round(out["audio_s"], 1), round(out["speech_s"], 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--hangs", type=int, nargs="+", default=[600, 500, 400])
    args = parser.parse_args()
    pcms = [p for path in mic_tracks(args.audio_root) if (p := read_pcm(path)) is not None]
    print(json.dumps(analyse(pcms, tuple(args.hangs)), indent=1))


if __name__ == "__main__":
    main()
