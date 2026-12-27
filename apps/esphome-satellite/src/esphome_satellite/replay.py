"""Plays a saved recording to the code as it is now, to see what it makes of the very same sound.

Everything runs as in the room except the two ends: the device is played from the file, and no assistant answers, so nothing is
switched, set or remembered. Speech to text is the configured server's.

Where the microphone stayed open while a reply played (``[listening] barge_in``), the reply is "said" again at the same place, silently and
with the same words, so that what was heard over it is judged again."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import wave
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from aioesphomeapi import VoiceAssistantEventType as Ev
from esphome_satellite.audio_server import AudioServer, Clip
from esphome_satellite.config import Config
from esphome_satellite.device import Handler
from esphome_satellite.session import Session
from onmysayso_client.settings import ConfigError
from onmysayso_client.wyoming_client import WyomingTranscriber
from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.transport import SAMPLE_RATE, Transcriber
from onmysayso_voice.transport.raw_audio import DIR_ENV, RecordingSettings

CHUNK = 1024  # bytes, 32 ms: what a device sends
FINISH_S = 30.0  # a request that takes longer to understand is given up


@dataclass(frozen=True)
class Reply:
    """What was said while the microphone was open, and where in its sound (bytes from the start of the run)."""

    start: int
    pcm: bytes
    rate: int
    announcement: bool = False  # it answered nothing: a timer, say


@dataclass(frozen=True)
class Run:
    """What the microphone sent from one wake word, button press or follow-up to the next."""

    identity: str
    at: float  # when it began, Unix time
    pcm: bytes
    replies: tuple[Reply, ...] = ()
    judged: tuple[str, ...] = ()  # what was made of each thing heard over them
    stopped: bool = False  # one of them was stopped on the device, which a replay cannot do


def load_runs(call: Path) -> list[Run]:
    try:
        events = [json.loads(line) for line in (call / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        mic = next(e for e in events if e["event"] == "microphone_start")
        with wave.open(str(call / Path(mic["file"]).name)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ConfigError(f"{call}: not a microphone recording")
            # A recording that is still going on, or was cut off, has no length in its header yet.
            pcm = (call / Path(mic["file"]).name).read_bytes()[44:]
    except (OSError, ValueError, StopIteration, KeyError, wave.Error, EOFError) as e:
        raise ConfigError(f"{call} is not a recording of this program: {type(e).__name__}: {e}") from e
    starts = [e for e in events if e["event"] == "run_start"]
    if not starts:
        raise ConfigError(f"{call}: nobody spoke to a room device in this recording")
    ends = [e["offset_bytes"] for e in starts[1:]] + [len(pcm) - len(pcm) % 2]
    said = _replies(call, events)
    judged: list[list[str]] = []  # by run, in the order they were written: one can come after the last sound of its run
    stopped: list[bool] = []
    for e in events:
        if e["event"] == "run_start":
            judged.append([])
            stopped.append(False)
        elif e["event"] == "over_reply" and judged:
            judged[-1].append(e["why"])
        elif e["event"] == "stopped_on_device" and stopped:
            stopped[-1] = True
    return [Run(e.get("identity", mic["identity"]), e["time_ns"] / 1e9, pcm[(at := e["offset_bytes"]):end],
                tuple(replace(r, start=r.start - at) for r in said if at <= r.start < end),
                tuple(why), cut)
            for e, end, why, cut in zip(starts, ends, judged, stopped, strict=True) if end > e["offset_bytes"]]


def _replies(call: Path, events: list[dict[str, Any]]) -> list[Reply]:
    begun = [e for e in events if e["event"] == "reply_start"]
    if not begun:
        return []
    about = next(e for e in events if e["event"] == "call_start")
    sound = (call / Path(about["reply_file"]).name).read_bytes()[44:]
    ends = [*(e["reply_offset_bytes"] for e in begun[1:]), len(sound)]
    return [Reply(e["offset_bytes"], sound[e["reply_offset_bytes"]:end], about["reply_rate"], e["announcement"]) for e, end in zip(begun, ends, strict=True)]


class _Recorded:
    """In place of ``Device``: its microphone is the file, and what it plays is not heard."""

    muted, up, wants_flac, can_listen_while_playing = False, True, False, True

    def __init__(self, words: dict[str, str]) -> None:
        self._words = {account: word for word, account in words.items()}
        self._streaming, self._over, self._ready = False, asyncio.Event(), asyncio.Event()
        self._handler: Handler | None = None
        self._playing: asyncio.Task[None] | None = None
        self.streaming_at = 0  # how far into the recording it is
        self.play_s = 0.0

    async def run(self, handler: Handler) -> None:
        self._handler = handler
        handler.on_state(None)
        self._ready.set()
        await asyncio.Event().wait()

    def event(self, kind: Ev, **_data: str) -> None:
        if kind in (Ev.VOICE_ASSISTANT_STT_VAD_END, Ev.VOICE_ASSISTANT_RUN_END):
            self._streaming = False
        if kind is Ev.VOICE_ASSISTANT_RUN_END:
            self._over.set()

    def announce(self, url: str, *, then_listen: bool) -> None:
        raise AssertionError("nothing is said in a replay")

    def play(self, url: str) -> None:
        self._playing = asyncio.create_task(self._quiet(self.play_s))

    async def _quiet(self, after_s: float = 0.0) -> None:
        assert self._handler is not None
        await asyncio.sleep(after_s)
        await self._handler.on_player_quiet()

    async def wake_words_on(self, on: bool) -> None:
        pass  # it has none to switch: a replay is woken by what was recorded

    def stop_playing(self) -> None:
        if self._playing is not None:
            self._playing.cancel()
            self._playing = asyncio.create_task(self._quiet())

    async def reach(self, offset: int) -> bool:
        """Wait until this much was heard. False: it stopped listening before."""
        while self._streaming and self.streaming_at < offset:  # noqa: ASYNC110 - the microphone sets no event
            await asyncio.sleep(0.01)
        return self._streaming

    async def hear(self, run: Run) -> bool:
        """At the speed it was said, then silence for as long as the microphone would have stayed open. False: it never ended."""
        await self._ready.wait()
        assert self._handler is not None
        self._streaming, self.streaming_at = True, 0
        self._over.clear()
        await self._handler.on_start(self._words.get(run.identity))
        began, i = time.monotonic(), 0
        while self._streaming:
            await self._handler.on_audio(run.pcm[i * CHUNK:(i + 1) * CHUNK].ljust(CHUNK, b"\0"))
            i += 1
            self.streaming_at = i * CHUNK
            await asyncio.sleep(max(0.0, began + i * CHUNK / 2 / SAMPLE_RATE - time.monotonic()))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._over.wait(), FINISH_S)
        return self._over.is_set()


class _Handed(AudioServer):
    """In place of the server the device fetches from: a reply counts as fetched as soon as there is one."""

    def offer(self, clip: Clip) -> str:
        clip.fetched_at = time.monotonic()
        return ""


class _Listener:
    """In place of the assistant and its voice, and around the speech server: notes what reaches them, and says what was said then."""

    knows_voice_sessions = True  # as the core does, so that a turn gets the account it gets there

    def __init__(self, stt: Transcriber, device: _Recorded, rate: int) -> None:
        self._device, self.sample_rate = device, rate
        self._left, self._saying = list[tuple[Reply, str]](), b""
        self._stt, self.heard, self.asked, self.failed = stt, list[str](), list[str](), ""

    async def transcribe(self, pcm: bytes) -> str:
        try:
            text = await self._stt.transcribe(pcm)
        except Exception as e:
            self.failed = f"{type(e).__name__}: {e}"
            raise
        self.heard.append(text.strip())
        return text

    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess) -> str:
        self.asked.append(text)
        while self._left:
            reply, words = self._left.pop(0)
            if self._device.streaming_at <= reply.start + len(reply.pcm) * SAMPLE_RATE // reply.rate:  # not over before this was asked
                if not await self._device.reach(reply.start):
                    break
                self._saying, self._device.play_s = reply.pcm, len(reply.pcm) / 2 / reply.rate
                return words
        return ""

    async def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        pcm, self._saying = self._saying, b""
        if pcm:
            yield pcm

    async def prepare(self, run: Run) -> None:
        """The words of its replies are needed to tell their echo from a person."""
        self._left = [(r, (await self._stt.transcribe(_for_stt(r))).strip() or "…") for r in run.replies if not r.announcement]


def _for_stt(reply: Reply) -> bytes:
    sound = np.frombuffer(reply.pcm[:len(reply.pcm) // 2 * 2], "<i2")
    at = np.arange(0, len(sound), reply.rate / SAMPLE_RATE)
    return np.interp(at, np.arange(len(sound)), sound).astype("<i2").tobytes()


def load_requests(directory: Path) -> list[dict[str, Any]]:
    """The core's request log: what was made of it at the time."""
    if not (files := sorted(directory.glob("requests-*.jsonl"))):
        raise ConfigError(f"{directory} holds no request log (it is <state_dir>/request-log of the core)")
    return [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines()]


async def replay(cfg: Config, runs: list[Run], *, before: list[dict[str, Any]] | None = None, stt: Transcriber | None = None,
                 say: Callable[[str], None] = print, **parts: Any) -> int:
    """Prints what each run comes to now, and next to it what the core was asked ``before``. Returns how many differ, never ended or could not be transcribed."""
    known = {s.identity for s in cfg.speakers()}
    if strangers := {r.identity for r in runs} - known:
        raise ConfigError(f"the recording has {len(strangers)} account(s) that this configuration does not know")
    device = _Recorded(dict(cfg.wake_words))
    ear = _Listener(stt or WyomingTranscriber(cfg.stt.host, cfg.stt.port, language=cfg.stt_language), device, cfg.tts_sample_rate)
    cfg = replace(cfg, speaker=None, target_words=2000, detail_words=2000)  # heard by nobody, and as long as it was
    then, began = 0.0, time.monotonic()  # when it was said, and since when it is said again: pauses are not waited for, but they count
    env = {k: v for k, v in os.environ.items() if k != DIR_ENV}  # a replay is not recorded again
    session = Session(replace(cfg, recording=RecordingSettings()), environ=env, **{"stt": ear, "brain": ear, "tts": ear, "stand_in": device, **parts}, clock=lambda: then + time.monotonic() - began)
    judged = list[str]()
    session.transport.on_judged = judged.append
    session.transport.server = _Handed()
    task, bad = asyncio.create_task(session.run()), 0
    try:
        for run, following in zip(runs, [*runs[1:], None], strict=True):
            ear.heard.clear()
            ear.asked.clear()
            judged.clear()
            ear.failed = ""
            if cfg.barge_in:
                try:
                    await ear.prepare(run)
                except Exception as e:  # noqa: BLE001 - whatever the server's client raises: said, counted, and on to the next run
                    say(f"{datetime.fromtimestamp(run.at):%H:%M:%S}  what was said to them: SPEECH TO TEXT FAILED  {type(e).__name__}: {e}")
                    bad += 1
                    continue
            differs = False
            then, began = run.at, time.monotonic()
            ended = await device.hear(run)
            say(f"{datetime.fromtimestamp(run.at):%H:%M:%S}  {len(run.pcm) / 2 / SAMPLE_RATE:4.1f} s  {session.transport.speaker.identity}")
            if ear.failed:
                say(f"    SPEECH TO TEXT FAILED  {ear.failed}")
                bad += 1
                continue
            say(f"    heard  {' | '.join(ear.heard) or '(nothing)'}")
            say(f"    asked  {' | '.join(ear.asked) or '(nothing)'}" + ("" if ended else "   IT NEVER ENDED"))
            if run.stopped:
                say("    a reply was stopped on the device then; here it is said to its end")
            if run.judged and not cfg.barge_in:
                say("    over a reply  not judged: barge_in is off here")
            if cfg.barge_in and (judged or run.judged):
                say(f"    over a reply  {' | '.join(judged) or '(nothing)'}")
                say(f"    before        {'the same' if tuple(judged) == run.judged else ' | '.join(run.judged) or '(nothing)'}")
                differs = tuple(judged) != run.judged
            if before is not None:
                until = following.at if following is not None else run.at + 120
                was = [r["heard"] for r in before if r.get("device_id") == cfg.core.device_id
                       and run.at <= datetime.fromisoformat(r["ts"]).timestamp() < until]
                # Nothing there is no difference: the core never saves what children, guests or an off-the-record person said.
                say(f"    before {'the same' if was == ear.asked else ' | '.join(was) or '(not in the request log)'}")
                differs = differs or (bool(was) and was != ear.asked)
            bad += differs or not ended
    finally:
        session.quit()
        await task
    return bad
