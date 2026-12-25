"""Plays a saved recording to the code as it is now, to see what it makes of the very same sound.

Everything runs as in the room except the two ends: the device is played from the file, and no assistant answers, so nothing is
switched, set or remembered. Speech to text is the configured server's."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from aioesphomeapi import VoiceAssistantEventType as Ev
from esphome_satellite.config import Config
from esphome_satellite.device import Handler
from esphome_satellite.session import Session
from librarian_client.settings import ConfigError
from librarian_client.wyoming_client import WyomingTranscriber
from librarian_voice.speakerid.access import TurnAccess
from librarian_voice.transport import SAMPLE_RATE, Transcriber
from librarian_voice.transport.raw_audio import DIR_ENV

CHUNK = 1024  # bytes, 32 ms: what a device sends
FINISH_S = 30.0  # a request that takes longer to understand is given up


@dataclass(frozen=True)
class Run:
    """What the microphone sent from one wake word, button press or follow-up to the next."""

    identity: str
    at: float  # when it began, Unix time
    pcm: bytes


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
    return [Run(e.get("identity", mic["identity"]), e["time_ns"] / 1e9, pcm[e["offset_bytes"]:end])
            for e, end in zip(starts, ends, strict=True) if end > e["offset_bytes"]]


class _Recorded:
    """In place of ``Device``: its microphone is the file, and it has nothing to say."""

    muted, up = False, True

    def __init__(self, words: dict[str, str]) -> None:
        self._words = {account: word for word, account in words.items()}
        self._streaming, self._over, self._ready = False, asyncio.Event(), asyncio.Event()
        self._handler: Handler | None = None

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

    def stop_playing(self) -> None: ...

    async def hear(self, run: Run) -> bool:
        """At the speed it was said, then silence for as long as the microphone would have stayed open. False: it never ended."""
        await self._ready.wait()
        assert self._handler is not None
        self._streaming = True
        self._over.clear()
        await self._handler.on_start(self._words.get(run.identity))
        began, i = time.monotonic(), 0
        while self._streaming:
            await self._handler.on_audio(run.pcm[i * CHUNK:(i + 1) * CHUNK].ljust(CHUNK, b"\0"))
            i += 1
            await asyncio.sleep(max(0.0, began + i * CHUNK / 2 / SAMPLE_RATE - time.monotonic()))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._over.wait(), FINISH_S)
        return self._over.is_set()


class _Listener:
    """In place of the assistant and around the speech server: notes what reaches them."""

    knows_voice_sessions = True  # as the core does, so that a turn gets the account it gets there

    def __init__(self, stt: Transcriber) -> None:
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
        return ""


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
    ear = _Listener(stt or WyomingTranscriber(cfg.stt.host, cfg.stt.port, language=cfg.stt_language))
    device = _Recorded(dict(cfg.wake_words))
    then, began = 0.0, time.monotonic()  # when it was said, and since when it is said again: pauses are not waited for, but they count
    env = {k: v for k, v in os.environ.items() if k != DIR_ENV}  # a replay is not recorded again
    session = Session(cfg, environ=env, stt=ear, brain=ear, stand_in=device, clock=lambda: then + time.monotonic() - began, **parts)
    task, bad = asyncio.create_task(session.run()), 0
    try:
        for run, following in zip(runs, [*runs[1:], None], strict=True):
            ear.heard.clear()
            ear.asked.clear()
            ear.failed = ""
            then, began = run.at, time.monotonic()
            ended = await device.hear(run)
            say(f"{datetime.fromtimestamp(run.at):%H:%M:%S}  {len(run.pcm) / 2 / SAMPLE_RATE:4.1f} s  {session.transport.speaker.identity}")
            if ear.failed:
                say(f"    SPEECH TO TEXT FAILED  {ear.failed}")
                bad += 1
                continue
            say(f"    heard  {' | '.join(ear.heard) or '(nothing)'}")
            say(f"    asked  {' | '.join(ear.asked) or '(nothing)'}" + ("" if ended else "   IT NEVER ENDED"))
            if before is not None:
                until = following.at if following is not None else run.at + 120
                was = [r["heard"] for r in before if r.get("device_id") == cfg.core.device_id
                       and run.at <= datetime.fromisoformat(r["ts"]).timestamp() < until]
                # Nothing there is no difference: the core never saves what children, guests or an off-the-record person said.
                say(f"    before {'the same' if was == ear.asked else ' | '.join(was) or '(not in the request log)'}")
                bad += bool(was) and was != ear.asked and ended
            bad += not ended
    finally:
        session.quit()
        await task
    return bad
