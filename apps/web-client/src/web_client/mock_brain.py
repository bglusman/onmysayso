"""Canned behaviour for the mock server: reply text, a generated tone, timer phrases. No models, no network."""

from __future__ import annotations

import math
import re
import struct

GUEST_MARKER = "Guest mode, I won't remember this. "
TONE_RATE = 24000
FRAME_BYTES = 4800  # 100 ms of 24 kHz mono PCM16
_TIMER = re.compile(r"\btimer\s+for\s+(\d{1,4}|an?|one)\s+(second|minute|hour)s?\b", re.I)
MAX_TIMER_S = 86400  # a day; well under the protocol's notify duration_s maximum
_UNIT_S = {"second": 1, "minute": 60, "hour": 3600}


def timer_request(text: str) -> tuple[int, str] | None:
    """(seconds, spoken form) for "set a timer for 2 minutes", else None."""
    m = _TIMER.search(text)
    if not m:
        return None
    n = 1 if m.group(1).lower() in ("a", "an", "one") else int(m.group(1))
    unit = m.group(2).lower()
    if n * _UNIT_S[unit] > MAX_TIMER_S:
        return None  # refused: the mock never emits a notify the protocol would reject
    return n * _UNIT_S[unit], f"{n} {unit}{'' if n == 1 else 's'}"


def reply_for(text: str, guest: bool, timer: tuple[int, str] | None) -> str:
    body = f"Timer set for {timer[1]}." if timer else f"Mock reply: I heard \"{text}\". Nothing was sent anywhere."
    return (GUEST_MARKER if guest else "") + body


def reply_chunks(reply: str) -> list[str]:
    """Word-by-word deltas, so the page shows a streaming reply."""
    words = reply.split(" ")
    return [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]


def canned_transcript(n_bytes: int) -> str:
    return f"canned transcript of {n_bytes / 32000:.1f} seconds of audio"


def partial_for(n_bytes: int) -> str | None:
    """A growing partial: one more word per quarter second of audio received."""
    words = canned_transcript(n_bytes).split()
    k = min(len(words), n_bytes // 8000)
    return " ".join(words[:k]) if k else None


def tone_pcm(seconds: float = 0.5, rate: int = TONE_RATE) -> bytes:
    """A two-note chirp (440 Hz then 660 Hz) as PCM16 LE mono, faded in and out so it does not click."""
    n = int(seconds * rate)
    fade = int(0.02 * rate)
    out = []
    for i in range(n):
        f = 440.0 if i < n // 2 else 660.0
        env = min(1.0, i / fade, (n - 1 - i) / fade)
        out.append(int(0.25 * 32767 * env * math.sin(2 * math.pi * f * i / rate)))
    return struct.pack(f"<{n}h", *out)


def frames(pcm: bytes, size: int = FRAME_BYTES) -> list[bytes]:
    return [pcm[i:i + size] for i in range(0, len(pcm), size)]
