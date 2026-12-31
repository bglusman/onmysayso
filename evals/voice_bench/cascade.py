"""Baseline cascade engine wrapping the real ``VoiceCore`` with in-process fakes on the bench clock."""

from __future__ import annotations

import asyncio
import re
from collections import deque
from collections.abc import AsyncIterator, Callable

from evals.audio_loop.fakes import REPLY, TTS_RATE, Timing
from evals.voice_bench.cases import CaseScript, tone_samples
from evals.voice_bench.engine import (
    FRAME_MS,
    Abilities,
    Ask,
    Audio,
    Clock,
    EngineEvent,
    Heard,
    ManualClock,
    Said,
    TimesLabel,
    TurnOver,
    Yielded,
    Flush,
    check_frame,
)
from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker, VoiceCore
from onmysayso_voice.transport.fake import FakeTransport
from onmysayso_voice.transport.policy import BargeIn, MuteWhilePlaying, PlaybackPolicy
from onmysayso_voice.transport.segment import EnergyVad, Segmenter
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.transport.wake_gate import WAKE_WORD, WakeGate

_CORRECTION_RE = re.compile(r"\b(?:wait\s+no|no\s+sorry|sorry\s+no|actually|i\s+mean|make\s+that)\b", re.I)
_ACTION_RE = re.compile(r"\b(turn\s+on|turn\s+off|switch\s+on|switch\s+off|dim|set)\b\s+(.*)", re.I)
_SPEAKER_ID = "@bench:example.org"


def _audible_pcm(duration_ms: float, sample_rate: int = TTS_RATE, *, freq_hz: float = 360.0, amp: float = 0.12) -> bytes:
    n = max(1, int(round(duration_ms * sample_rate / 1000.0)))
    import numpy as np

    samples = (amp * np.sin(2.0 * np.pi * freq_hz * np.arange(n, dtype=np.float64) / sample_rate)).astype(np.float32)
    return (samples * np.float32(32767.0)).astype("<i2").tobytes()


def extract_core_request(text: str) -> str | None:
    if (m := _ACTION_RE.search(" ".join(text.strip().split()))) is None:
        return None
    verb, parts = m.group(1).lower(), _CORRECTION_RE.split(m.group(2).strip())
    if len(parts) > 1:
        tail = parts[-1].strip(" ,.")
        return tail.lower() if _ACTION_RE.match(tail) else f"{verb} {tail}".strip()
    return f"{verb} {parts[0]}".strip()


class _ClockPolicy:
    ignore_ms = 0

    def __init__(self, inner: PlaybackPolicy, transport: _BenchTransport) -> None:
        self._inner, self._transport = inner, transport

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return self._inner.listen(speaker, playing=playing)

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0, played_ms: int = 0) -> bool:
        return self._inner.barge_in(speaker, playing=playing, speaking=speaking, speech_ms=speech_ms, played_ms=self._transport.played_ms())


class _BenchTransport(FakeTransport):
    """Plays queued TTS audio frame by frame on the bench clock and drops unplayed audio on stop()."""

    def __init__(self, clock: Clock, on_event: Callable[[EngineEvent], None]) -> None:
        super().__init__()
        self._clock, self._on_event = clock, on_event
        self._play_start_ms: float | None = None
        self._audio_end_ms = 0.0
        self._stopped = asyncio.Event()
        self._queue: deque[tuple[float, bytes, int]] = deque()

    def played_ms(self) -> int:
        return int(max(0.0, self._clock.now_ms() - self._play_start_ms)) if self._play_start_ms is not None else 0

    def flush_due(self, now_ms: float) -> None:
        while self._queue and self._queue[0][0] <= now_ms:
            at_ms, pcm, sr = self._queue.popleft()
            self._on_event(Audio(at_ms, pcm, sr))

    async def join(self) -> None:
        await super().join()
        self.add_speaker(Speaker(_SPEAKER_ID, Tier.ADULT))

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        now = self._clock.now_ms()
        if self._play_start_ms is None:
            self._play_start_ms = now
            self._stopped.clear()
        cursor = max(self._audio_end_ms, now)
        frame_bytes = max(2, (sample_rate * FRAME_MS // 1000) * 2)
        total = len(pcm) // 2 * 2
        off = 0
        while off < total:
            chunk = pcm[off : off + frame_bytes]
            self._queue.append((cursor, chunk, sample_rate))
            cursor += (len(chunk) / (2 * sample_rate)) * 1000.0
            off += frame_bytes
        self._audio_end_ms = cursor
        self.flush_due(now)

    async def drain(self) -> None:
        while not self._stopped.is_set() and (rem := self._audio_end_ms - self._clock.now_ms()) > 0:
            await (self._clock.sleep_ms(rem, self._stopped) if isinstance(self._clock, ManualClock) else self._clock.sleep_ms(rem))
        self.flush_due(self._clock.now_ms())
        self._play_start_ms, self._audio_end_ms = None, 0.0

    async def stop(self) -> None:
        now = self._clock.now_ms()
        self.flush_due(now)
        if self._play_start_ms is not None and (now < self._audio_end_ms or self._queue):
            self._on_event(Flush(now))
            self._on_event(Yielded(now, "cut"))
        self._queue.clear()
        self._play_start_ms, self._audio_end_ms = None, 0.0
        self._stopped.set()


class _FakeServices:
    sample_rate = TTS_RATE

    def __init__(self, script: CaseScript, clock: Clock, timing: Timing, on_event: Callable[[EngineEvent], None]) -> None:
        self._script, self._clock, self._timing, self._on_event, self._seq = script, clock, timing, on_event, 0
        self._pending: dict[str, asyncio.Future[tuple[str, bool]]] = {}
        self._tts_chunk = _audible_pcm(float(timing.tts_chunk_ms), TTS_RATE)

    async def transcribe(self, pcm: bytes) -> str:
        end_ms, dur_ms = self._clock.now_ms(), len(pcm) / (2 * SAMPLE_RATE) * 1000.0
        await self._clock.sleep_ms(self._timing.stt_s * 1000.0)
        if text := self._script.words_in(max(0.0, end_ms - dur_ms), end_ms):
            self._on_event(Heard(self._clock.now_ms(), text))
        return text

    async def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        t = self._timing
        await self._clock.sleep_ms(t.tts_first_s * 1000.0)
        self._on_event(Said(self._clock.now_ms(), text))
        audio_s = min(t.tts_audio_s, 0.4 * len(text.split()))  # "One moment, please." does not take as long as an answer
        for _ in range(max(1, int(audio_s * 1000 / t.tts_chunk_ms))):
            yield self._tts_chunk
            await self._clock.sleep_ms(t.tts_pace_s * 1000.0)

    def deliver(self, call_id: str, text: str, ok: bool) -> None:
        if (fut := self._pending.pop(call_id, None)) is not None and not fut.done():
            fut.set_result((text, ok))

    def cancel_all(self) -> None:
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.cancel()
        self._pending.clear()

    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess) -> str:
        if (req := extract_core_request(text)) is not None:
            self._seq += 1
            cid = f"c{self._seq}"
            fut: asyncio.Future[tuple[str, bool]] = asyncio.get_running_loop().create_future()
            self._pending[cid] = fut
            self._on_event(Ask(self._clock.now_ms(), cid, req))
            ans_text, ok = await fut
            return f"Done. {ans_text}." if ok else f"Sorry, {ans_text}."
        await self._clock.sleep_ms(self._timing.token_first_s * 1000.0)
        return REPLY


class CascadeEngine:
    """Real ``VoiceCore`` (Segmenter, EnergyVad, WakeGate, BargeIn, barge_words) with preset timed fakes."""

    def __init__(
        self,
        script: CaseScript,
        *,
        timing: Timing | None = None,
        barge_in: bool = True,
        barge_words: int = 2,
        unfinished_wait_s: float = 0.8,
        hang_ms: int = 600,
    ) -> None:
        self._script, self._timing, self._barge_in = script, timing or Timing(), barge_in
        self._barge_words, self._unfinished_wait_s, self._hang_ms = (barge_words if barge_in else 0), unfinished_wait_s, hang_ms
        self._clock: Clock | None = None
        self._on_event: Callable[[EngineEvent], None] | None = None
        self._transport: _BenchTransport | None = None
        self._svc: _FakeServices | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def name(self) -> str:
        return "cascade"

    @property
    def abilities(self) -> Abilities:
        return Abilities(transcript_in=True, transcript_out=True, asks_core=True, full_duplex=self._barge_in)

    @property
    def times(self) -> TimesLabel:
        return "preset"

    @property
    def realtime(self) -> bool:
        return False

    def _on_core_event(self, event: str, detail: str) -> None:
        if event == "turn" and detail in ("heard", "cut", "no_reply", "error") and self._clock and self._on_event:
            self._on_event(TurnOver(self._clock.now_ms()))

    async def start(self, clock: Clock, on_event: Callable[[EngineEvent], None]) -> None:
        self._clock, self._on_event = clock, on_event
        t, svc = _BenchTransport(clock, on_event), _FakeServices(self._script, clock, self._timing, on_event)
        inner: PlaybackPolicy = BargeIn(min_speech_ms=250, ignore_ms=200) if self._barge_in else MuteWhilePlaying()
        core = VoiceCore(
            transcriber=svc, synthesizer=svc, brain=svc, policy=_ClockPolicy(inner, t), vad_factory=EnergyVad,
            segmenter_factory=lambda vad: Segmenter(vad, hang_ms=self._hang_ms), guard_s=0.0, keep_history=False,
            game_timeout_s=0.0, wake_gate=WakeGate(mode=WAKE_WORD, clock=lambda: clock.now_ms() / 1000.0),
            unfinished_wait_s=self._unfinished_wait_s, barge_words=self._barge_words, barge_pause=False,
            on_event=self._on_core_event,
            clock=lambda: clock.now_ms() / 1000.0,
            sleep=lambda s: clock.sleep_ms(s * 1000.0),
        )
        self._transport, self._svc, self._task = t, svc, asyncio.create_task(core.run(t))
        for _ in range(4):
            await asyncio.sleep(0)

    async def feed(self, pcm: bytes) -> None:
        check_frame(pcm)
        assert self._transport is not None and self._clock is not None
        self._transport.feed(_SPEAKER_ID, pcm)
        self._transport.flush_due(self._clock.now_ms())
        for _ in range(5):
            await asyncio.sleep(0)

    async def answer(self, call_id: str, text: str, ok: bool) -> None:
        if self._svc is not None:
            self._svc.deliver(call_id, text, ok)
            for _ in range(5):
                await asyncio.sleep(0)

    async def stop(self) -> None:
        if isinstance(self._clock, ManualClock):
            self._clock.release_all()
        if self._svc is not None:
            self._svc.cancel_all()
        if self._transport is not None:
            self._transport.end_speaker(_SPEAKER_ID)
            self._transport.close()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except (TimeoutError, asyncio.CancelledError):
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
            self._task = None


__all__ = ["CascadeEngine", "extract_core_request", "tone_samples"]
