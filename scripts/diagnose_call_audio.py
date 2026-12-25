"""Summarize a private call recording without exporting audio or transcript text.

Usage: python scripts/diagnose_call_audio.py "$ONMYSAYSO_RAW_AUDIO_DIR/CALL_DIRECTORY"
Time alignment is approximate: it uses the microphone start event and the WAV sample clock.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import wave

import numpy as np


FRAME_MS = 20
SPEECH_RMS = 500.0  # same threshold as the live EnergyVad


def intervals(events: list[dict]) -> list[tuple[int, int]]:
    """Spans of completed replies. Replies are sequential, so a reply_start with no reply_drained (a barge-in or
    a failed reply) is discarded when the next reply starts instead of being paired with a later drain."""
    start: int | None = None
    spans: list[tuple[int, int]] = []
    for event in events:
        if event.get("event") == "reply_start":
            start = event["time_ns"]
        elif event.get("event") == "reply_drained" and start is not None:
            spans.append((start, event["time_ns"]))
            start = None
    return spans


def read_events(path: Path) -> tuple[list[dict], int]:
    """Events from a call log, skipping blank lines and counting unparsable ones (a call that was killed mid-write)."""
    events: list[dict] = []
    malformed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            malformed += 1
    return events, malformed


def microphone_summary(call: Path, event: dict, speaking: list[tuple[int, int]]) -> dict:
    if Path(event["file"]).name != event["file"]:
        raise ValueError("microphone file must be a plain name inside the call directory")
    path = call / event["file"]
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("unexpected microphone WAV format")
        header_frames = wav.getnframes()
        samples = np.frombuffer(wav.readframes(header_frames), dtype="<i2")
    samples_per_frame = 16000 * FRAME_MS // 1000
    count = len(samples) // samples_per_frame
    frames = samples[: count * samples_per_frame].reshape(count, samples_per_frame).astype(np.float32)
    rms = np.sqrt(np.mean(frames * frames, axis=1)) if count else np.array([])
    speech = rms >= SPEECH_RMS
    start = int(event["time_ns"])
    during = np.fromiter(
        (any(a <= start + i * FRAME_MS * 1_000_000 < b for a, b in speaking) for i in range(count)),
        dtype=bool,
        count=count,
    )
    return {
        "file": event["file"],
        "identity": event.get("identity"),
        "header_unfinalized": header_frames == 0 and path.stat().st_size > 44,  # call killed before the WAV was closed
        "duration_s": round(len(samples) / 16000, 2),
        "speech_s_approx": round(int(speech.sum()) * FRAME_MS / 1000, 2),
        "moderate_level_s_approx": round(int((rms >= 200).sum()) * FRAME_MS / 1000, 2),
        "peak_frame_rms": round(float(rms.max()), 1) if count else 0.0,
        "speech_while_assistant_s_approx": round(int((speech & during).sum()) * FRAME_MS / 1000, 2),
        "speech_outside_assistant_s_approx": round(int((speech & ~during).sum()) * FRAME_MS / 1000, 2),
    }


def summarize(call: Path) -> dict:
    events, malformed = read_events(call / "events.jsonl")
    speaking = intervals(events)
    return {
        "call": call.name,
        "malformed_event_lines": malformed,
        "assistant_replies_completed": len(speaking),
        "assistant_replies_interrupted": sum(e.get("event") == "reply_start" for e in events) - len(speaking),
        "microphones": [microphone_summary(call, event, speaking) for event in events
                        if event.get("event") == "microphone_start"],
        "training_attempts": sum(event.get("event") == "training_attempt" for event in events),
        "training_labels": sum(event.get("event") == "training_label" for event in events),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("call_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.call_dir), indent=2))


if __name__ == "__main__":
    main()
