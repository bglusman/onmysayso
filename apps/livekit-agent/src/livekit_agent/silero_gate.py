"""A speech model as the first gate of barge-in: is this audio a human voice at all (not a tap, a chair or a click)?

The Silero VAD that ships with the livekit-agents silero plugin (already a dependency; ONNX, CPU) behind the core's
``VoiceActivity`` interface: 30 ms frames in, buffered into the model's 512-sample windows. One instance per speaker (the
model carries state between windows)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from livekit.plugins.silero.onnx_model import OnnxModel, new_inference_session

RATE = 16_000
THRESHOLD = 0.5  # the model's own speech probability cut-off


@lru_cache(maxsize=1)
def _session() -> Any:
    return new_inference_session(True)


class SileroVoice:
    def __init__(self, threshold: float = THRESHOLD, model: Any = None) -> None:
        self._model = model or OnnxModel(onnx_session=_session(), sample_rate=RATE)
        self._threshold, self._buf, self._prob = threshold, np.zeros(0, dtype=np.float32), 0.0

    def is_speech(self, frame: bytes) -> bool:
        """True if the latest complete model window of the audio so far is a voice."""
        x = np.frombuffer(frame[: len(frame) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, x])
        n = self._model.window_size_samples
        while len(self._buf) >= n:
            self._prob = float(self._model(self._buf[:n]))
            self._buf = self._buf[n:]
        return self._prob >= self._threshold
