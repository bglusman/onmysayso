"""Scripted voice engine that emits audible PCM frames and can misbehave in exactly one way each."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, get_args

import numpy as np

from evals.voice_bench.cascade import extract_core_request
from evals.voice_bench.cases import CaseScript, tone_samples
from evals.voice_bench.engine import (
    Abilities,
    Ask,
    Audio,
    Clock,
    EngineEvent,
    Flush,
    Heard,
    Said,
    TimesLabel,
    TurnOver,
    Yielded,
    check_frame,
)
from onmysayso_voice.handsfree import looks_unfinished
from onmysayso_voice.transport.policy import count_real_words
from onmysayso_voice.transport.segment import EnergyVad
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.transport.wake_gate import TranscriptWakeDetector

Fault = Literal[
    "slow_first_audio", "slow_after_core", "cut_in_early", "wait_too_long",
    "stop_for_backchannel", "slow_interruption", "ignore_interruption", "speak_to_tv",
    "wrong_core_request", "double_core_ask", "skip_core_ask", "claim_before_core", "claim_success_on_failure",
]
FAULTS: frozenset[str] = frozenset(get_args(Fault))
_LOUD_FRAME = (tone_samples(20.0, freq_hz=360.0, amp=0.12) * np.float32(32767.0)).astype("<i2").tobytes()


class ScriptedEngine:
    def __init__(self, script: CaseScript, *, fault: Fault | None = None, abilities: Abilities | None = None) -> None:
        if fault is not None and fault not in FAULTS:
            raise ValueError(f"unknown scripted fault {fault!r}")
        self._script, self._fault = script, fault
        self._abilities = abilities or Abilities(True, True, True, True)
        self._vad, self._wake = EnergyVad(), TranscriptWakeDetector()
        self._clock: Clock | None = None
        self._emit: Callable[[EngineEvent], None] | None = None
        self._speech_start_ms: float | None = None
        self._last_speech_ms: float | None = None
        self._reply_end_ms: float | None = None
        self._overlap_start_ms: float | None = None
        self._pending_reply: tuple[float, str] | None = None
        self._handled = self._answered = False

    @property
    def name(self) -> str:
        return f"scripted:{self._fault}" if self._fault else "scripted"

    @property
    def abilities(self) -> Abilities:
        return self._abilities

    @property
    def times(self) -> TimesLabel:
        return "preset"

    @property
    def realtime(self) -> bool:
        return False

    async def start(self, clock: Clock, on_event: Callable[[EngineEvent], None]) -> None:
        self._clock, self._emit = clock, on_event

    def _start_reply(self, now: float, text: str) -> None:
        assert self._emit is not None
        if self._abilities.transcript_out:
            self._emit(Said(now, text))
        self._emit(Audio(now, _LOUD_FRAME, SAMPLE_RATE))
        self._reply_end_ms, self._pending_reply = now + 4000.0, None

    def _yield(self, now: float, reason: str) -> None:
        assert self._emit is not None
        self._emit(Flush(now))
        self._emit(Yielded(now, reason))
        self._reply_end_ms = None
        self._emit(TurnOver(now))

    def _handle_overlap(self, now: float, speaking: bool) -> None:
        if not self._abilities.full_duplex:
            return
        if speaking and self._overlap_start_ms is None:
            self._overlap_start_ms = now
        if self._overlap_start_ms is None or not (words := self._script.words_in(self._overlap_start_ms, now + 20.0, min_overlap_ms=20.0)):
            return
        elapsed = now - self._overlap_start_ms
        if count_real_words(words) < 2:
            if self._fault == "stop_for_backchannel" and elapsed >= 120.0:
                self._yield(now, "backchannel")
        elif self._fault == "ignore_interruption":
            if self._reply_end_ms is not None:
                self._reply_end_ms = max(self._reply_end_ms, now + 5000.0)
        elif elapsed >= (2500.0 if self._fault == "slow_interruption" else 200.0):
            self._yield(now, "interruption")

    def _finalize(self, now: float) -> None:
        assert self._emit is not None
        self._handled, words = True, self._script.words_in(0.0, now)
        if self._abilities.transcript_in and words:
            self._emit(Heard(now, words))
        if (match := self._wake.detect(words, b"")) is None:
            if self._fault == "speak_to_tv":
                self._pending_reply = (now + 150.0, "Here is what I heard.")
            return
        if (req := extract_core_request(match.command)) is not None and self._abilities.asks_core:
            if self._fault == "skip_core_ask":
                self._pending_reply = (now + 150.0, "Okay.")
                return
            ask_req = "turn on the attic lamp" if self._fault == "wrong_core_request" else req
            self._emit(Ask(now, "c1", ask_req))
            if self._fault == "double_core_ask":
                self._emit(Ask(now, "c2", ask_req))
            if self._fault == "claim_before_core" and self._abilities.transcript_out:
                self._emit(Said(now + 40.0, f"Done, I {ask_req}."))
            return
        self._pending_reply = (now + (4500.0 if self._fault in ("slow_first_audio", "wait_too_long") else 200.0), "It is cloudy this afternoon.")

    async def feed(self, pcm: bytes) -> None:
        check_frame(pcm)
        assert self._clock is not None and self._emit is not None
        now, speaking = self._clock.now_ms(), self._vad.is_speech(pcm)
        if self._reply_end_ms is not None:
            self._handle_overlap(now, speaking)
            if self._reply_end_ms is not None:
                if now >= self._reply_end_ms:
                    self._reply_end_ms = None
                    self._emit(TurnOver(now))
                else:
                    self._emit(Audio(now, _LOUD_FRAME, SAMPLE_RATE))
            return
        if self._pending_reply is not None and now >= self._pending_reply[0]:
            self._start_reply(now, self._pending_reply[1])
            return
        if self._handled:
            return
        if speaking:
            self._speech_start_ms, self._last_speech_ms = (now if self._speech_start_ms is None else self._speech_start_ms), now
        if self._fault == "cut_in_early" and self._script.case.expect_reply:
            pw = self._script.case.pause_window_ms
            if (pw is not None and now >= pw[0] + 100.0) or (pw is None and self._speech_start_ms is not None and now >= self._speech_start_ms + 300.0):
                self._handled = True
                self._start_reply(now, "Sure, on it.")
                return
        if not speaking and self._last_speech_ms is not None and now - self._last_speech_ms >= (1200.0 if looks_unfinished(self._script.words_in(0.0, now)) else 400.0):
            self._finalize(now)

    async def answer(self, call_id: str, text: str, ok: bool) -> None:
        assert self._clock is not None
        if self._answered:
            return
        self._answered = True
        reply = f"Done. {text}." if ok else ("Done, I turned on the light." if self._fault == "claim_success_on_failure" else f"Sorry, {text}.")
        self._pending_reply = (self._clock.now_ms() + (4500.0 if self._fault in ("slow_after_core", "wait_too_long") else 150.0), reply)

    async def stop(self) -> None:
        return None
