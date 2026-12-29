"""Cut one speaker's continuous 16 kHz audio into utterances: a small hangover VAD segmenter (pure, no I/O)."""

from __future__ import annotations

import array
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.turn_detector import SilenceHangDetector, StreamingTurnDetector, TurnSignal

log = logging.getLogger(__name__)

FRAME_MS = 30
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2
# Kept from before speech was noticed. A model VAD needs 200 to 400 ms to notice a quiet voice, and the first word is lost without them.
LEAD_MS = 450
# Bounds for detectors opted into off-loop scoring (``is_slow = True``).
SLOW_QUEUE_FRAMES = 1024  # bounded pending-audio buffer per speaker (~30.7 s / ~960 KiB at 30 ms/frame); overflow falls back to silence
SLOW_MAX_HOLD_MS = 3990  # max trailing-silence ms a slow detector's hold may delay turn end (floor: hang_ms)
SLOW_CALL_TIMEOUT_S = 1.0  # max wall time for one slow push_frame/reset call before treating it as hung


def _detector_name(obj: object) -> str:
    try:
        name = getattr(obj, "name", None)
    except Exception:  # noqa: BLE001 - diagnostic label must never mask the original error
        name = None
    if isinstance(name, str) and name:
        return name
    try:
        qual = getattr(obj, "__name__", None)
    except Exception:  # noqa: BLE001 - diagnostic label must never mask the original error
        qual = None
    if isinstance(qual, str) and qual:
        return qual
    return type(obj).__name__


class VoiceActivity(Protocol):
    def is_speech(self, frame: bytes) -> bool:
        """One ``FRAME_MS`` frame."""
        ...


class EnergyVad:
    """RMS above a fixed level. Good enough for tests and quiet rooms; inject a model VAD for noisy ones."""

    def __init__(self, rms: float = 500.0) -> None:
        self.rms = rms

    def is_speech(self, frame: bytes) -> bool:
        s = array.array("h")
        s.frombytes(frame[: len(frame) // 2 * 2])
        return bool(s) and math.sqrt(sum(x * x for x in s) / len(s)) >= self.rms


class _SlowDetectorWorker:
    """Runs one ``is_slow`` detector on a dedicated daemon thread per ``Segmenter`` (one per speaker).

    All caller methods (``poll``, ``push``, ``reset``, ``stop``) are non-blocking. Frames reach the
    detector strictly contiguously and in order within each epoch; when the worker is behind,
    queued frames are coalesced into one ``push_frame`` step carrying contiguous PCM and the
    newest frame's metadata so slow detectors do not fall behind indefinitely. Calling ``reset``
    drops any still-queued frames from earlier epochs and schedules ``det.reset()`` before the
    next frame.
    """

    def __init__(self, det: StreamingTurnDetector, *, name: str, needs_utterance: bool,
                 queue_frames: int, call_timeout_s: float) -> None:
        self._det = det
        self.name = name
        self.needs_utterance = needs_utterance
        self._max_frames = max(1, queue_frames)
        self._call_timeout_s = call_timeout_s
        self._cond = threading.Condition()
        self._pending_frames = bytearray()
        self._pending_count = 0
        self._pending_last_epoch = 0
        self._pending_last_silence_id = 0
        self._pending_last_is_speech = False
        self._pending_last_silence_ms = 0
        self._pending_last_utterance = b""
        self._results: deque[tuple[int, int, TurnSignal]] = deque(maxlen=self._max_frames)
        self._epoch = 0
        self._reset_epoch: int | None = None
        self._in_flight_since: float | None = None
        self._in_flight_where = "push_frame"
        self._failed: tuple[str, str] | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, name=f"turn-detector-{name}", daemon=True)
        self._thread.start()

    def _clear_pending_locked(self) -> None:
        self._pending_frames = bytearray()
        self._pending_count = 0
        self._pending_last_epoch = 0
        self._pending_last_silence_id = 0
        self._pending_last_is_speech = False
        self._pending_last_silence_ms = 0
        self._pending_last_utterance = b""

    def _check_health_locked(self) -> tuple[str, str] | None:
        if self._failed is not None:
            return self._failed
        if self._in_flight_since is not None and (time.monotonic() - self._in_flight_since) >= self._call_timeout_s:
            self._failed = (self._in_flight_where, "TimeoutError")
            self._stop = True
            self._reset_epoch = None
            self._clear_pending_locked()
            self._results.clear()
            self._cond.notify_all()
            return self._failed
        return None

    def _fail_locked(self, where: str, exc_type: str) -> tuple[str, str]:
        if self._failed is None:
            self._failed = (where, exc_type)
        self._stop = True
        self._reset_epoch = None
        self._clear_pending_locked()
        self._results.clear()
        self._cond.notify_all()
        return self._failed

    def reset(self, epoch: int) -> tuple[str, str] | None:
        with self._cond:
            if (fail := self._check_health_locked()) is not None:
                return fail
            if self._stop:
                return None
            self._epoch = epoch
            self._reset_epoch = epoch
            self._clear_pending_locked()
            self._results.clear()
            self._cond.notify()
            return None

    def poll(self, *, epoch: int, silence_id: int, eot_threshold: float) -> tuple[TurnSignal | None, tuple[str, str] | None]:
        with self._cond:
            if (fail := self._check_health_locked()) is not None:
                return None, fail
            chosen: TurnSignal | None = None
            while self._results:
                res_epoch, res_silence_id, sig = self._results.popleft()
                if res_epoch != epoch or silence_id == 0 or res_silence_id != silence_id:
                    continue
                if sig.end_of_turn >= eot_threshold:
                    self._results.clear()
                    return sig, None
                chosen = sig
            return chosen, None

    def push(self, *, epoch: int, silence_id: int, frame: bytes, is_speech: bool,
             silence_ms: int, utterance: bytes) -> tuple[str, str] | None:
        with self._cond:
            if (fail := self._check_health_locked()) is not None:
                return fail
            if self._stop:
                return None
            if self._pending_count >= self._max_frames:
                return self._fail_locked("push_frame", "Full")
            self._pending_frames.extend(frame)
            self._pending_count += 1
            self._pending_last_epoch = epoch
            self._pending_last_silence_id = silence_id
            self._pending_last_is_speech = is_speech
            self._pending_last_silence_ms = silence_ms
            self._pending_last_utterance = utterance
            self._cond.notify()
            return None

    def wait_idle(self, timeout_s: float | None = None) -> bool:
        """Wait until queued and in-flight work finishes (or the worker stops/fails)."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cond:
            while (
                not self._stop
                and self._failed is None
                and (self._pending_count > 0 or self._reset_epoch is not None or self._in_flight_since is not None)
            ):
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(timeout=remaining)
            return True

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._reset_epoch = None
            self._clear_pending_locked()
            self._results.clear()
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stop and self._reset_epoch is None and not self._pending_count:
                    self._cond.wait()
                if self._stop:
                    return
                if self._reset_epoch is not None:
                    self._reset_epoch = None
                    batch: tuple[int, int, bytes, bool, int, bytes] | None = None
                    self._in_flight_where = "reset"
                else:
                    batch = (
                        self._pending_last_epoch,
                        self._pending_last_silence_id,
                        bytes(self._pending_frames),
                        self._pending_last_is_speech,
                        self._pending_last_silence_ms,
                        self._pending_last_utterance,
                    )
                    self._clear_pending_locked()
                    self._in_flight_where = "push_frame"
                self._in_flight_since = time.monotonic()

            if batch is None:
                try:
                    self._det.reset()
                except Exception as exc:  # noqa: BLE001 - worker must never raise unhandled; type name only
                    with self._cond:
                        self._in_flight_since = None
                        self._fail_locked("reset", type(exc).__name__)
                    return
                with self._cond:
                    self._in_flight_since = None
                    self._cond.notify_all()
                continue

            batch_epoch, batch_silence_id, batch_frame, batch_is_speech, batch_silence_ms, batch_utterance = batch
            try:
                sig = self._det.push_frame(
                    batch_frame,
                    is_speech=batch_is_speech,
                    silence_ms=batch_silence_ms,
                    utterance=batch_utterance,
                )
                if not isinstance(sig, TurnSignal):
                    raise TypeError(f"expected TurnSignal, got {type(sig).__name__}")
            except Exception as exc:  # noqa: BLE001 - worker must never raise unhandled; type name only
                with self._cond:
                    self._in_flight_since = None
                    self._fail_locked("push_frame", type(exc).__name__)
                return

            with self._cond:
                self._in_flight_since = None
                if self._stop or self._failed is not None:
                    self._cond.notify_all()
                    return
                if batch_epoch == self._epoch and batch_silence_id != 0 and not sig.undecided:
                    self._results.append((batch_epoch, batch_silence_id, sig))
                self._cond.notify_all()


class Segmenter:
    """Feed arbitrary-sized chunks; ``push`` returns each finished utterance (PCM, leading lead-in included). An
    utterance ends after ``hang_ms`` of silence or at ``max_s``; speech shorter than ``min_ms`` is dropped.

    Pass ``turn_detector_factory`` to construct one ``StreamingTurnDetector`` per ``Segmenter`` (one per speaker).
    Frames delivered to ``push`` (idle, speech, and trailing silence) are forwarded contiguously in arrival order;
    frames dropped upstream by a playback policy (for example, while a reply plays under ``MuteWhilePlaying``) never
    reach the detector, and redundant ``reset()`` calls with no frames pushed since the previous reset are skipped.
    ``end_of_turn`` is consulted only on trailing-silence frames during an utterance. If the factory or detector
    raises or returns a non-``TurnSignal``, only the exception type name is logged (once) and this ``Segmenter``
    falls back to ``SilenceHangDetector``.

    Detectors with ``is_slow = True`` are scored on a dedicated daemon worker thread (one per ``Segmenter``) with
    a bounded pending-audio buffer (``SLOW_QUEUE_FRAMES``) so ``push`` never blocks. When behind,
    queued frames are coalesced into one contiguous ``push_frame`` step using the newest frame's
    metadata so detectors slower than ``FRAME_MS`` stay active with bounded memory. Late or stale
    answers for an earlier utterance or earlier silence pause are ignored. While no answer arrives
    for the current trailing-silence pause, ``hang_ms`` still ends the turn; an answer below
    ``eot_threshold`` holds the turn for at most ``SLOW_MAX_HOLD_MS`` (or ``hang_ms`` if larger).
    Queue overflow, a call exceeding ``SLOW_CALL_TIMEOUT_S``, or a detector error logs only the
    exception type name once and falls back to ``SilenceHangDetector``. Call ``close()`` when the
    speaker leaves to stop the worker thread.
    """

    def __init__(self, vad: VoiceActivity, *, hang_ms: int = 600, min_ms: int = 240, max_s: float = 30.0,
                 lead_ms: int = LEAD_MS,
                 turn_detector_factory: Callable[[], StreamingTurnDetector] | None = None,
                 eot_threshold: float = 0.5) -> None:
        self._vad = vad
        self._hang, self._min = hang_ms // FRAME_MS, max(1, min_ms // FRAME_MS)
        self._max, self._lead = int(max_s * 1000) // FRAME_MS, lead_ms // FRAME_MS
        self._slow_max_hold = max(self._hang, SLOW_MAX_HOLD_MS // FRAME_MS)
        self._fallback = SilenceHangDetector(hang_ms=self._hang * FRAME_MS)
        self._detector_failed = False
        self._turn_detector: StreamingTurnDetector = self._fallback
        self._slow: _SlowDetectorWorker | None = None
        if turn_detector_factory is not None:
            try:
                det = turn_detector_factory()
                is_slow = bool(getattr(det, "is_slow", False))
                needs_utterance = bool(det.needs_utterance) if is_slow else False
                det_name = _detector_name(det) if is_slow else ""
            except Exception as exc:  # noqa: BLE001 - an opt-in detector must never prevent a speaker from joining
                self._fallback_to_silence(_detector_name(turn_detector_factory), "__init__", exc)
            else:
                self._turn_detector = det
                if is_slow:
                    self._slow = _SlowDetectorWorker(
                        det,
                        name=det_name,
                        needs_utterance=needs_utterance,
                        queue_frames=SLOW_QUEUE_FRAMES,
                        call_timeout_s=SLOW_CALL_TIMEOUT_S,
                    )
        self._eot_threshold = eot_threshold
        self._carry = b""
        self.end_silence_ms: list[int] = []
        self._finished: list[int] = []
        self._pushed_since_reset = False
        self._epoch = 0
        self._next_silence_id = 0
        self._silence_id = 0
        self._slow_saw_hold = False
        self._reset_state(force_detector_reset=True)

    def _fallback_with_type(self, name: str, where: str, exc_type: str) -> None:
        if not self._detector_failed:
            self._detector_failed = True
            log.warning(
                "turn detector %s failed in %s (%s); falling back to %s (hang_ms=%d)",
                name,
                where,
                exc_type,
                self._fallback.name,
                self._fallback.hang_ms,
            )
        if self._slow is not None:
            self._slow.stop()
            self._slow = None
        self._turn_detector = self._fallback

    def _fallback_to_silence(self, name: str, where: str, exc: Exception) -> None:
        self._fallback_with_type(name, where, type(exc).__name__)

    def _reset_state(self, *, force_detector_reset: bool = False) -> None:
        self._utt: list[bytes] = []
        self._speech = 0
        self._base = 0
        self._quiet = 0
        self._recent: list[bytes] = []
        self._silence_id = 0
        self._slow_saw_hold = False
        if not force_detector_reset and not self._pushed_since_reset:
            return
        self._pushed_since_reset = False
        if self._slow is not None:
            self._epoch += 1
            worker = self._slow
            if (fail := worker.reset(self._epoch)) is not None:
                self._fallback_with_type(worker.name, fail[0], fail[1])
                self._fallback.reset()
            return
        if self._turn_detector is self._fallback:
            self._fallback.reset()
            return
        det = self._turn_detector
        try:
            det.reset()
        except Exception as exc:  # noqa: BLE001 - an opt-in detector must never kill the speaker's audio loop
            self._fallback_to_silence(_detector_name(det), "reset", exc)
            self._fallback.reset()

    def _push_slow_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int) -> TurnSignal:
        worker = self._slow
        assert worker is not None
        sig, fail = worker.poll(epoch=self._epoch, silence_id=self._silence_id, eot_threshold=self._eot_threshold)
        if fail is not None:
            self._fallback_with_type(worker.name, fail[0], fail[1])
            return self._fallback.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms)
        if silence_ms > 0 and sig is not None:
            if sig.end_of_turn >= self._eot_threshold:
                return sig
            self._slow_saw_hold = True
        utterance = b"".join(self._utt) if (self._utt and worker.needs_utterance) else b""
        if (push_fail := worker.push(
            epoch=self._epoch,
            silence_id=self._silence_id,
            frame=frame,
            is_speech=is_speech,
            silence_ms=silence_ms,
            utterance=utterance,
        )) is not None:
            self._fallback_with_type(worker.name, push_fail[0], push_fail[1])
            return self._fallback.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms)
        if silence_ms == 0:
            return TurnSignal(end_of_turn=0.0)
        if self._slow_saw_hold:
            return TurnSignal(end_of_turn=1.0 if self._quiet >= self._slow_max_hold else 0.0)
        return TurnSignal(end_of_turn=1.0 if self._quiet >= self._hang else 0.0)

    def _push_detector(self, frame: bytes, *, is_speech: bool, silence_ms: int) -> TurnSignal:
        self._pushed_since_reset = True
        if self._slow is not None:
            return self._push_slow_frame(frame, is_speech=is_speech, silence_ms=silence_ms)
        if self._turn_detector is self._fallback:
            return self._fallback.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms)
        det = self._turn_detector
        try:
            utterance = b"".join(self._utt) if (self._utt and det.needs_utterance) else b""
            sig = det.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms, utterance=utterance)
            if not isinstance(sig, TurnSignal):
                raise TypeError(f"expected TurnSignal, got {type(sig).__name__}")
            if sig.undecided:
                return self._fallback.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms)
            return sig
        except Exception as exc:  # noqa: BLE001 - an opt-in detector must never kill the speaker's audio loop
            self._fallback_to_silence(_detector_name(det), "push_frame", exc)
            return self._fallback.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms)

    def close(self) -> None:
        """Stop the slow-detector worker thread (if any) without blocking. Safe to call repeatedly."""
        if self._slow is not None:
            self._slow.stop()
            self._slow = None
        self._turn_detector = self._fallback

    @property
    def speaking(self) -> bool:
        return bool(self._utt)

    @property
    def speech_ms(self) -> int:
        return (self._speech - self._base) * FRAME_MS

    @property
    def finished_speech_ms(self) -> list[int]:
        return list(self._finished)

    def mark(self) -> None:
        self._base = self._speech

    def snapshot(self) -> bytes:
        """The utterance in progress so far (lead-in included), without ending it; empty when none."""
        return b"".join(self._utt)

    def reset(self) -> None:
        self._carry = b""
        self._reset_state()

    def push(self, pcm: bytes) -> list[bytes]:
        self.end_silence_ms = []
        self._finished = []
        data, out = self._carry + pcm, []
        n = len(data) // FRAME_BYTES * FRAME_BYTES
        self._carry = data[n:]
        for i in range(0, n, FRAME_BYTES):
            if (u := self._frame(data[i:i + FRAME_BYTES])) is not None:
                out.append(u)
        return out

    def flush(self) -> bytes | None:
        """The utterance in progress when the stream ends (None if too short or none)."""
        u = self._finish()
        self.end_silence_ms = [self._quiet * FRAME_MS] if u is not None else []
        self.reset()
        return u

    def _frame(self, f: bytes) -> bytes | None:
        if self._vad.is_speech(f):
            if not self._utt:
                self._utt = list(self._recent)
            self._utt.append(f)
            self._speech += 1
            self._quiet = 0
            self._silence_id = 0
            self._slow_saw_hold = False
            # end_of_turn is ignored on speech frames; push keeps stateful detectors contiguous.
            self._push_detector(f, is_speech=True, silence_ms=0)
        elif self._utt:
            self._utt.append(f)
            self._quiet += 1
            if self._quiet == 1:
                self._next_silence_id += 1
                self._silence_id = self._next_silence_id
                self._slow_saw_hold = False
            sig = self._push_detector(f, is_speech=False, silence_ms=self._quiet * FRAME_MS)
            if sig.end_of_turn >= self._eot_threshold:
                return self._end()
        else:
            self._recent = (self._recent + [f])[-self._lead:] if self._lead else []
            # end_of_turn is ignored on idle frames; push keeps stateful detectors contiguous.
            self._push_detector(f, is_speech=False, silence_ms=0)
        if self._utt and len(self._utt) >= self._max:
            return self._end()
        return None

    def _finish(self) -> bytes | None:
        if self._utt and self._speech >= self._min:
            return b"".join(self._utt[: len(self._utt) - self._quiet])  # trailing silence trimmed
        return None

    def _end(self) -> bytes | None:
        u = self._finish()
        if u is not None:
            self.end_silence_ms.append(self._quiet * FRAME_MS)
            self._finished.append((self._speech - self._base) * FRAME_MS)
        self._reset_state()
        return u
