"""HTTP client for a DuplexJev model server (not part of this repository; reached through `ssh -L 8771:127.0.0.1:8771`)."""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.request
from typing import Any

import numpy as np
import soundfile as sf

URL = os.environ.get("DUPLEXJEV_URL", "http://127.0.0.1:8771/decide")
MODEL = os.environ.get("DUPLEXJEV_MODEL", "adventists-ai/DuplexJev-4B-Para")

TURN_Q = {"id": "turn", "text": "Has the user finished speaking?",
          "options": ["finished, the assistant can reply", "not finished, still talking",
                      "just a backchannel, not taking the turn", "hesitating or asking to wait"]}
BARGE_Q = {"id": "barge_in", "text": "Is the user trying to interrupt or take over the conversation?",
           "options": ["yes", "no"]}


def wav_bytes(x: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), sr, format="WAV")
    return buf.getvalue()


def decide(audio: np.ndarray | bytes, questions: list[dict[str, Any]], context: str | None = None,
           n_perm: int = 1) -> tuple[dict[str, Any], float, float]:
    """-> (answers, model_ms on the GPU, round-trip ms from this host)."""
    data = audio if isinstance(audio, bytes) else wav_bytes(audio)
    body = {"audio_b64": base64.b64encode(data).decode(), "questions": questions, "n_perm": n_perm}
    if context:
        body["context"] = context
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    return out["answers"], float(out["model_ms"]), (time.perf_counter() - t) * 1000
