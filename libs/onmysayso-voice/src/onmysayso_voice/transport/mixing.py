"""Two sounds at once: the assistant's voice over a book or music."""

from __future__ import annotations

import numpy as np


def mix_under(voice: bytes, stream: bytes) -> bytes:
    """``voice`` with a quarter of ``stream`` under it (both 16-bit mono at one rate): a reply or a timer stays clear."""
    over = np.frombuffer(voice, "<i2").astype(np.int32)
    under = np.frombuffer(stream[:len(voice)].ljust(len(voice), b"\0"), "<i2").astype(np.int32)
    return np.clip(over + under // 4, -32768, 32767).astype("<i2").tobytes()
