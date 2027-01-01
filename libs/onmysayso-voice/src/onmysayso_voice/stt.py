"""STT backends the assistant uses (MLX, Apple silicon): Whisper turbo and Qwen3-ASR behind one ``Backend`` shape.

Models load lazily inside the factories; weights come from the HF cache or ``~/onmysayso-data/vendor``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from onmysayso_voice.wake import whisper_hint_prompt

VENDOR = Path.home() / "onmysayso-data" / "vendor"


@dataclass
class Backend:
    transcribe: Callable  # (x float32 16 kHz, hints: list[str] | None) -> (text, info dict)
    hints: str  # how hints are passed, or "none"
    first_partial: Callable | None = None  # (x) -> (ms to first non-empty partial, n partial updates, final text)
    extra: dict = field(default_factory=dict)



def make_whisper() -> Backend:
    try:
        import mlx_whisper  # pyright: ignore[reportMissingImports] - not installed on Linux
    except ImportError as exc:
        raise ImportError("mlx-whisper is required for make_whisper; install onmysayso-voice[mlx]") from exc
    d = str(VENDOR / "mlx-whisper-turbo")

    def run(x, hints=None):
        prompt = whisper_hint_prompt(hints or [])
        r = mlx_whisper.transcribe(x, path_or_hf_repo=d, language="en", fp16=True, initial_prompt=prompt or None)
        segs = r.get("segments", [])
        assert not isinstance(segs, str), "whisper segments are a list"
        info = {"no_speech_prob": max((s["no_speech_prob"] for s in segs), default=None),
                "avg_logprob": min((s["avg_logprob"] for s in segs), default=None)}
        return str(r["text"]).strip(), info
    return Backend(run, "initial_prompt")


def make_qwen3_asr(repo: str = "mlx-community/Qwen3-ASR-0.6B-8bit") -> Backend:
    try:
        from mlx_audio.stt.utils import load_model  # pyright: ignore[reportMissingImports] - installed only on the STT host
    except ImportError as exc:
        raise ImportError("mlx-audio is required for make_qwen3_asr; install onmysayso-voice[mlx-audio]") from exc
    m = load_model(repo)

    def run(x, hints=None):
        return m.generate(x, language="English", hotwords=hints or None).text.strip(), {}
    return Backend(run, "hotwords (folded into system prompt)")
