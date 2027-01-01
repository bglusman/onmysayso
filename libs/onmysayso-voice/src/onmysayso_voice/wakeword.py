"""Hands-free backends: sherpa-onnx keyword spotter for "Librarian" and a streaming Silero VAD.

Wake engine (chosen 2026-12-08): sherpa-onnx 2.0.3 (Apache-2.0, PyPI 2026-11-22)
open-vocabulary KWS with the zipformer-gigaspeech-3.3M model (Apache-2.0, kws-models release). The keyword is
configured as BPE tokens, so "Librarian" needs no training run, no access key and no network. CPU only, one
thread. Model files live in ~/onmysayso-data/vendor/kws (outside the repo).

Heavy imports are lazy. Everything here only sees audio in memory; nothing is written or sent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 16000
VENDOR = Path.home() / "onmysayso-data" / "vendor"
KWS_DIR = VENDOR / "kws" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
SILERO_VAD = VENDOR / "silero-vad" / "silero_vad.onnx"
_TAG = "-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
# Phrases that all mean the wake word. The plural catches the common "Librarians" mishearing; STT confirm
# (onmysayso_voice.wake.match_wake) is the second stage either way.
WAKE_PHRASES = ("LIBRARIAN", "HEY LIBRARIAN", "LIBRARIANS")


# The BPE pieces of the usual phrases in this model, so the detector needs no tokenizer package (sentencepiece) for them.
_PIECES = {"LIBRARIAN": "\u2581LI B RA RI AN", "HEY LIBRARIAN": "\u2581HE Y \u2581LI B RA RI AN",
           "OK LIBRARIAN": "\u2581O K \u2581LI B RA RI AN", "LIBRARIANS": "\u2581LI B RA RI AN S"}


def keyword_lines(phrases: tuple[str, ...], score: float, threshold: float, bpe: Path) -> list[str]:
    pieces = dict(_PIECES)
    if other := [p for p in phrases if p not in pieces]:
        try:
            import sentencepiece as spm  # pyright: ignore[reportMissingImports] - only for phrases outside _PIECES
        except ImportError as exc:
            raise ImportError(
                "sentencepiece is required for wake phrases outside the built-in table; "
                "install onmysayso-voice[wake]"
            ) from exc
        sp = spm.SentencePieceProcessor(model_file=str(bpe))
        pieces |= {p: " ".join(sp.encode(p, out_type=str)) for p in other}
    return [f"{pieces[p]} :{score} #{threshold} @{p.replace(' ', '_')}" for p in phrases]


class KwsWake:
    """Streaming wake detector. ``feed(frame) -> True`` on the frame where "Librarian" is spotted."""

    def __init__(self, score: float = 2.0, threshold: float = 0.15, phrases: tuple[str, ...] = WAKE_PHRASES,
                 model_dir: Path = KWS_DIR, threads: int = 1) -> None:
        import tempfile

        import sherpa_onnx
        if not (model_dir / "tokens.txt").exists():
            raise FileNotFoundError(f"KWS model missing at {model_dir}; see apps/ptt-demo/README.md (Hands-free)")
        self.score, self.threshold = score, threshold
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("\n".join(keyword_lines(phrases, score, threshold, model_dir / "bpe.model")) + "\n")
            kw = f.name
        self.k = sherpa_onnx.KeywordSpotter(
            tokens=str(model_dir / "tokens.txt"), encoder=str(model_dir / f"encoder{_TAG}"),
            decoder=str(model_dir / f"decoder{_TAG}"), joiner=str(model_dir / f"joiner{_TAG}"),
            keywords_file=kw, num_threads=threads, provider="cpu", keywords_score=score,
            keywords_threshold=threshold)
        Path(kw).unlink(missing_ok=True)
        self.s = self.k.create_stream()
        self.heard = ""  # after a hit: which phrase (its words joined by "_")

    def feed(self, x: np.ndarray) -> bool:
        self.s.accept_waveform(SR, np.asarray(x, np.float32))
        hit = False
        while self.k.is_ready(self.s):
            self.k.decode_stream(self.s)
            if found := self.k.get_result(self.s):
                hit, self.heard = True, found
                self.k.reset_stream(self.s)
        return hit

    def reset(self) -> None:
        self.s = self.k.create_stream()


class StreamVad:
    """Per-frame Silero VAD speech flag (sherpa-onnx), for end of turn. Frames of any length are re-chunked."""

    def __init__(self, threshold: float = 0.5, model: Path = SILERO_VAD) -> None:
        import sherpa_onnx
        if not model.exists():
            raise FileNotFoundError(f"Silero VAD model missing at {model}")
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(model)
        cfg.silero_vad.threshold = threshold
        cfg.silero_vad.min_silence_duration = 0.1
        cfg.silero_vad.min_speech_duration = 0.1
        cfg.sample_rate = SR
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
        self.win = cfg.silero_vad.window_size
        self._buf = np.zeros(0, np.float32)
        self.speech = False

    def feed(self, x: np.ndarray) -> bool:
        self._buf = np.concatenate([self._buf, np.asarray(x, np.float32)])
        while len(self._buf) >= self.win:
            self.vad.accept_waveform(self._buf[:self.win])
            self._buf = self._buf[self.win:]
            self.speech = bool(self.vad.is_speech_detected())
            while not self.vad.empty():
                self.vad.pop()  # segments are not needed; drop them so nothing accumulates
        return self.speech

    def reset(self) -> None:
        self.vad.reset()
        self._buf = np.zeros(0, np.float32)
        self.speech = False
