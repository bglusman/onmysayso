"""Whole-conversation scene tests driving the REAL pieces together:
- ``esphome_satellite.transport.EspTransport`` + ``ResetPolicy``
- ``onmysayso_client.hearing.CeilingPicker``
- ``onmysayso_client.playback.PlaybackMode``
- ``onmysayso_voice.transport.VoiceCore`` + ``WakeGate`` + ``TranscriptWakeDetector`` + ``EnergyVad``
- ``onmysayso_voice.speakerid.introduce.Introductions`` + ``VoicePicker`` / ``SavedVoices``
- ``core-py`` ``household.brain.HouseholdBrain`` + ``PersistentTimerScheduler``

Faked (no sockets): the ESPHome device (reusing ``espfakes.FakeDevice`` with an in-memory
``AudioServer`` because sandboxed runs block loopback ``connect()``), STT (``espfakes.Stt``),
the voice embedder (deterministic tone-keyed vectors), the chat model (``ScriptedLLM``), the
hosted and local decision models (separate ``SceneNoulClient`` instances), and the satellite-to-core
client (``HouseholdBridge`` stands in for ``onmysayso_client.core_brain.CoreBrain`` in process; only
``_limit_for`` is imported, so ``CoreBrain``'s websocket framing, account rejection, session guard,
and limit forwarding are not exercised here).

Where the current code does the wrong thing for a person at home, the scene is NOT weakened
or skipped; it is marked ``xfail(strict=True)`` with a one-line user-experience reason.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aioesphomeapi import MediaPlayerEntityState, MediaPlayerState, SwitchState
from espfakes import FakeDevice, Stt, Tts, config, until

from esphome_satellite.audio_server import Clip
from esphome_satellite.config import Config
from esphome_satellite.transport import ECHO_SETTLE_MS, EspTransport, Phase, ResetPolicy
from onmysayso_client import people as sat_people
from onmysayso_client.hearing import CeilingPicker
from onmysayso_client.core_brain import _limit_for
from onmysayso_client.playback import PlaybackMode
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.introduce import Introductions
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import ProfileStore, Role
from onmysayso_voice.transport import BargeIn, EnergyVad, TranscriptWakeDetector, VoiceCore, WakeGate

CORE_DIR = Path(__file__).resolve().parents[3] / "core-py"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from household.brain import HouseholdBrain  # noqa: E402
from household.config import parse_config as parse_household_config  # noqa: E402

# Made-up household names and accounts.
MAYA = "kitchen-maya"
ROBIN = "kitchen-robin"
PIP = "kitchen-pip"
UNKNOWN = "kitchen-unknown"
SAT_ID = "kitchen-voice"
SAT_TOKEN = "scene-token-not-a-secret"
ROOM = "kitchen"
SAMPLE_RATE = 16000

# Voice carrier frequencies (Hz) survive VAD silence trimming and chunking.
_VOICE_HZ: dict[str, float] = {"maya": 250.0, "robin": 550.0, "pip": 850.0, "stranger": 1150.0}
_VOICE_VEC: dict[str, np.ndarray] = {
    "maya": np.eye(8, dtype=np.float32)[0],
    "robin": np.eye(8, dtype=np.float32)[1],
    "pip": np.eye(8, dtype=np.float32)[2],
    "stranger": np.eye(8, dtype=np.float32)[3],
}


def utterance_pcm(who: str, seconds: float = 0.9, *, level: float = 0.25) -> bytes:
    """Speech-like PCM carrying a faint tone identifying ``who`` for ``SceneEmbedder``."""
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    carrier = 0.18 * np.sin(2 * np.pi * _VOICE_HZ[who] * t)
    bed = np.random.default_rng(7).uniform(-1, 1, n).astype(np.float32) * level
    return (np.clip(carrier + bed, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class SceneEmbedder:
    """Deterministic voice embedder keyed by the dominant carrier bin of ``utterance_pcm``."""

    def __init__(self) -> None:
        self.overrides: dict[str, np.ndarray] = {}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(x) < 160:
            return np.zeros(8, dtype=np.float32)
        spec = np.abs(np.fft.rfft(x.astype(np.float32)))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)
        best = min(_VOICE_HZ, key=lambda name: abs(float(freqs[int(np.argmax(spec[1:] + 1e-12)) + 1]) - _VOICE_HZ[name]))
        # Measure energy specifically near each known carrier to avoid broadband noise bias.
        energies = {
            name: float(spec[(np.abs(freqs - hz) < 20.0)].max(initial=0.0))
            for name, hz in _VOICE_HZ.items()
        }
        best = max(energies, key=lambda name: energies[name])
        return self.overrides.get(best, _VOICE_VEC[best]).copy()


def _score_vector(base: str, other: str, cosine_to_base: float) -> np.ndarray:
    """Unit vector with exact cosine similarity ``cosine_to_base`` to ``base`` and the rest on ``other``."""
    c = float(np.clip(cosine_to_base, -1.0, 1.0))
    return (c * _VOICE_VEC[base] + np.sqrt(max(0.0, 1.0 - c * c)) * _VOICE_VEC[other]).astype(np.float32)


# ---------------------------------------------------------------------------- in-memory audio + device


class InMemoryAudioServer:
    """Replaces ``AudioServer``'s TCP socket with direct in-memory clip streaming."""

    def __init__(self) -> None:
        self._clip: Clip | None = None
        self.where = "in-memory"

    def offer(self, clip: Clip) -> str:
        self._clip = clip
        return f"http://in-memory{clip.path}"

    def take(self, url: str) -> Clip | None:
        clip = self._clip
        path = url.removeprefix("http://in-memory")
        if clip is None or clip.path != path or clip.fetched_at is not None:
            return None
        return clip

    def cut(self) -> None:
        pass

    async def close(self) -> None:
        self._clip = None


class SceneDevice(FakeDevice):
    """Reuses ``FakeDevice``'s firmware state machine without opening loopback sockets."""

    def __init__(self, server: InMemoryAudioServer, *, speed: float = 40.0, wake_words: list[str] | None = None) -> None:
        super().__init__(speed=speed)
        self._server = server
        self._handler: Any = None
        self._announcing = False
        self._usual_words = list(wake_words or ["okay_nabu"])
        self.words = list(self._usual_words)
        self.wake_words_active: list[str] | None = list(self._usual_words)
        self.wake_words_switched_off = False
        self.up = False
        self.muted = False
        self.wants_flac = False
        self.can_listen_while_playing = True
        self._ids = {"Okay Nabu": "okay_nabu", "Hey Jarvis": "hey_jarvis"}
        self.wake_word_changes: list[list[str]] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _track(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def run(self, handler: Any) -> None:
        self._handler = handler

        def state(s: Any) -> None:
            if isinstance(s, SwitchState) and s.key == 2 and s.state != self.muted:
                self.muted = s.state
                handler.on_mute()
            elif isinstance(s, MediaPlayerEntityState) and s.key == 1:
                was, self._announcing = self._announcing, s.state is MediaPlayerState.ANNOUNCING
                if was and not self._announcing:
                    self._track(handler.on_player_quiet())

        async def start(_conv: str, _flags: int, _settings: Any, wake_word: str | None) -> int | None:
            mapped = None if wake_word is None else self._ids.get(wake_word, wake_word)
            if await handler.on_start(mapped) is False:
                return None
            return 0

        async def audio(data: bytes, _second: bytes | None = None) -> None:
            await handler.on_audio(data)

        async def finished(_msg: Any) -> None:
            await handler.on_played()

        self.subscribe_states(state)
        self.subscribe_voice_assistant(
            handle_start=start, handle_stop=handler.on_stop, handle_audio=audio, handle_announcement_finished=finished
        )
        self.up = True
        handler.on_state(None)
        await asyncio.Event().wait()

    def event(self, kind: Any, **data: str) -> None:
        self.send_voice_assistant_event(kind, data or None)

    def announce(self, url: str, *, then_listen: bool) -> None:
        self._track(self.send_voice_assistant_announcement_await_response(url, 600.0, "…", start_conversation=then_listen))

    def play(self, url: str) -> None:
        self.media_player_command(1, media_url=url, announcement=True)

    def stop_playing(self) -> None:
        self.media_player_command(1, command=None, announcement=True)

    async def wake_words_on(self, on: bool) -> None:
        wanted = list(self._usual_words) if on else []
        if self.words != wanted:
            self.words = wanted
            self.wake_words_active = list(wanted)
            self.wake_words_switched_off = not on
            self.wake_word_changes.append(wanted)

    async def hear(self, pcm: bytes, pace_s: float = 0.0002) -> None:
        await super().hear(pcm, pace_s=pace_s)

    async def _fetch(self, url: str) -> None:
        clip = self._server.take(url)
        if clip is None:
            return
        clip.fetch()
        buf = bytearray()
        async for pcm in clip.chunks():
            buf += pcm
            await asyncio.sleep(len(pcm) / (2 * clip.rate) / self.speed)
        self.heard.append(bytes(buf))


# ---------------------------------------------------------------------------- fake models + bridge


class ScriptedLLM:
    """Fake OpenAI-compatible chat model matching ``FakeLLM.chat``'s interface."""

    def __init__(self, handler: Callable[[str, list[dict[str, Any]], bool], Any] | None = None) -> None:
        self._handler = handler
        self.calls: list[list[dict[str, Any]]] = []
        self.user_texts: list[str] = []
        self.tool_results: list[str] = []

    def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
        self.calls.append(messages)
        after_tool = bool(messages) and messages[-1].get("role") == "tool"
        user = next((str(msg.get("content", "")) for msg in reversed(messages) if msg.get("role") == "user"), "")
        if after_tool:
            self.tool_results.append(str(messages[-1].get("content", "")))
        else:
            self.user_texts.append(user)
        if self._handler is not None:
            yield from self._handler(user, messages, after_tool)
            return
        yield ("text", "It is three o'clock.")


class ExpectedSceneFailure(AssertionError):
    """Base for assertion errors tied to a specific documented strict xfail."""


class _IntroMicClosed(ExpectedSceneFailure):
    pass


class _QuestionMicClosed(ExpectedSceneFailure):
    pass


class _QuestionAnswerDropped(ExpectedSceneFailure):
    pass


class _TimerMicNotOpened(ExpectedSceneFailure):
    pass


class _ChatterNotDropped(ExpectedSceneFailure):
    pass


class _StaleWindowOpen(ExpectedSceneFailure):
    pass


class _ShortStrangerAnswered(ExpectedSceneFailure):
    pass


class _TvQuestionMicClosed(ExpectedSceneFailure):
    pass


async def check_no_leaked_threads(threads_before: set[int | None], context: str) -> None:
    """Assert no memory-writer or other unexpected threads outlive shutdown."""
    # memory-writer must already be stopped synchronously by HouseholdBrain.shutdown().
    writers = [t.name for t in threading.enumerate() if t.ident not in threads_before and t.name == "memory-writer"]
    assert not writers, f"memory-writer thread(s) left alive after shutdown ({context}): {writers}"
    # Short-lived daemon threads (e.g. addressed-log / skill-router) may still be finishing a sleep.
    deadline = time.monotonic() + 1.0
    while True:
        leaked = [
            t.name for t in threading.enumerate()
            if t.ident not in threads_before and not t.name.startswith("asyncio_")
        ]
        if not leaked or time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.02)
    assert not leaked, f"thread(s) left alive after {context}: {leaked}"


class SceneNoulClient:
    """Fake decision model returning configurable addressed probability per utterance."""

    def __init__(self, score: float | Callable[[str, str], float] = 0.9, *, delay_s: float = 0.0) -> None:
        self._score = score
        self.delay_s = delay_s
        self._release = threading.Event()
        self.calls: list[dict[str, Any]] = []

    def release(self) -> None:
        """Wake any in-flight simulated delay so background log threads exit promptly at teardown."""
        self._release.set()

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        payload = json.loads(state)
        self.calls.append(payload)
        if self.delay_s:
            self._release.wait(self.delay_s)
        s = self._score(payload["utterance"], payload["source"]) if callable(self._score) else self._score
        return {"addressed": float(s)}, None, 1.0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        return {k: (0.99 if k == "none" else 0.01) for k in options}, None, 1.0


class _BridgeConn:
    """In-process stand-in for a gateway WebSocket connection feeding ``notify`` back to ``VoiceCore``."""

    def __init__(self, account: str, on_notify: Callable[[str, m.Notify], None]) -> None:
        self.account = account
        self.room = ROOM
        self.busy = False
        self.smoke = False
        self.sent: list[Any] = []
        self.stoppable = (False, False)  # as ``CoreBrain`` keeps the core's ``program.state``: (running, here)
        self._on_notify = on_notify

    async def send_stoppable(self, running: bool, here: bool) -> None:
        self.stoppable = (running, here)

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)
        if isinstance(msg, m.Notify):
            self._on_notify(self.account, msg)

    async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
        self.sent.append((code, msg, turn_id))


class HouseholdBridge:
    """In-process adapter presenting the real ``HouseholdBrain`` with ``CoreBrain``'s interface."""

    accepts_check = True
    accepts_voice_context = True
    accepts_known_by = True
    accepts_turn_source = True
    accepts_spoken_question = True
    knows_voice_sessions = True

    def __init__(self, hh_brain: HouseholdBrain, hh_dev: Any) -> None:
        self.brain = hh_brain
        self.hh_dev = hh_dev
        self._conns: dict[str, _BridgeConn] = {}
        self._identified: set[str] = set()
        self._notify_sink: Callable[[str, str, str, str | None, int | None], None] | None = None
        self.notify_states: list[tuple[str, str]] = []
        self._household_sink: Callable[[str, str, str, int | None], None] | None = None
        self._seen_notify: set[str] = set()
        self._turn_seq = 0
        self._ignored: dict[str, bool] = {}
        self._verbatim: dict[str, bool] = {}
        self._turn_flags: dict[str, tuple[bool, bool]] = {}
        self._listen_tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self.turns: list[dict[str, Any]] = []
        self.listen_events: list[tuple[str, str | None]] = []

    def _spawn_listen(self, coro: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        task = loop.create_task(coro)
        self._listen_tasks.add(task)
        task.add_done_callback(self._listen_tasks.discard)

    def _any_conn(self, identity: str | None = None) -> _BridgeConn | None:
        if identity is not None and (conn := self._conns.get(identity.strip().lower())) is not None:
            return conn
        return next(iter(self._conns.values()), None)

    def listen_start(self, identity: str, source: str = "wake") -> None:
        self.listen_events.append(("start", source))
        if (conn := self._any_conn(identity)) is not None:
            self._spawn_listen(self.brain.on_listen_start(self.hh_dev, conn, source))

    def listen_end(self) -> None:
        self.listen_events.append(("end", None))
        if (conn := self._any_conn()) is not None:
            self._spawn_listen(self.brain.on_listen_end(self.hh_dev, conn))

    def set_notify_sink(self, sink: Callable[[str, str, str, str | None, int | None], None] | None) -> None:
        self._notify_sink = sink

    def set_household_notify_sink(self, sink: Callable[[str, str, str, int | None], None] | None) -> None:
        self._household_sink = sink

    def notify_state(self, _account: str, notify_id: str, state: str) -> None:
        self.notify_states.append((notify_id, state))
        self.brain.timers.announcement_state(self.hh_dev.device_id, notify_id, state)

    def _deliver_notify(self, account: str, msg: m.Notify) -> None:
        if msg.notify_id in self._seen_notify or self._notify_sink is None:
            return
        self._seen_notify.add(msg.notify_id)
        if msg.household and self._household_sink is not None:
            self._household_sink(account, msg.notify_id, msg.text, msg.expires_in_s)
            return
        self._notify_sink(account, msg.kind, msg.text, msg.label, msg.duration_s)

    async def ensure_conn(self, account: str) -> _BridgeConn:
        key = account.strip().lower()
        conn = self._conns.get(key)
        if conn is None:
            conn = _BridgeConn(key, self._deliver_notify)
            self._conns[key] = conn
            await self.brain.on_connect(self.hh_dev, conn)
        if key not in self._identified:
            await self.brain.on_speaker_message(self.hh_dev, conn, m.SpeakerIdentify(account=key, method="account"))
            self._identified.add(key)
        return conn

    def take_ignored(self, identity: str) -> bool:
        return self._ignored.pop(identity.strip().lower(), False)

    def take_verbatim(self, identity: str) -> bool:
        return self._verbatim.pop(identity.strip().lower(), False)

    def turn_flags(self, identity: str) -> tuple[bool, bool]:
        return self._turn_flags.get(identity.strip().lower(), (False, False))

    def plays_here(self) -> bool:
        return any(conn.stoppable[1] for conn in self._conns.values())

    def take_listening_mode(self, identity: str) -> str | None:
        return None

    async def reply(
        self,
        text: str,
        history: list[dict[str, str]],
        access: Any,
        *,
        check: Any = None,
        listening_mode: str | None = None,
        reply_max_words: int | None = None,
        turn_source: str | None = None,
        spoken_question: str | None = None,
        known_by: KnownBy | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_interim: Callable[[str], None] | None = None,
    ) -> str:
        del history, on_interim
        if self._listen_tasks:
            await asyncio.gather(*list(self._listen_tasks), return_exceptions=True)
        acct = (access.person or "").strip().lower()
        conn = await self.ensure_conn(acct)
        self._turn_seq += 1
        turn_id = f"t-{self._turn_seq}"
        limit = _limit_for(access)
        speaker = m.TurnSpeaker(
            account=acct,
            check=m.InlineSpeakerCheck(score=check.score, mixed=bool(check.mixed)) if check is not None else None,
            voice=m.SpeakerVoice(how=known_by.how, why=known_by.why or None, nearest=known_by.nearest or None, saved=known_by.saved, alike=known_by.alike)
            if known_by is not None
            else None,
        )
        await self.brain.on_turn_start(self.hh_dev, conn, turn_id, speaker)
        parts: list[str] = []
        extra = {"spoken_question": spoken_question} if spoken_question is not None else {}
        async for delta in self.brain.reply(
            conn=conn,
            device=self.hh_dev,
            turn_id=turn_id,
            text=text,
            mode="normal",
            guest=False,
            child=False,
            speaker=speaker,
            privacy_hint=limit,
            listening_mode=listening_mode,
            reply_max_words=reply_max_words,
            turn_source=turn_source,
            **extra,
        ):
            parts.append(delta)
            if on_delta is not None:
                on_delta(delta)
        ignored = self.brain.take_ignored(acct, turn_id)
        verbatim = self.brain.take_verbatim(acct, turn_id)
        self._ignored[acct] = ignored
        self._verbatim[acct] = verbatim
        self._turn_flags[acct] = self.brain.take_turn_flags(acct, turn_id)
        self.turns.append({
            "turn_id": turn_id,
            "account": acct,
            "text": text,
            "turn_source": turn_source,
            "spoken_question": spoken_question,
            "known_by": known_by.how if known_by else None,
            "limit": limit,
            "ignored": ignored,
            "reply": "".join(parts),
        })
        await self.brain.on_turn_done(self.hh_dev, conn)
        return "".join(parts)

    async def game_timeout(self, identity: str) -> str:
        acct = identity.strip().lower()
        conn = self._conns.get(acct)
        if conn is None:
            return ""
        self._turn_seq += 1
        turn_id = f"gt-{self._turn_seq}"
        await self.brain.on_turn_start(self.hh_dev, conn, turn_id, m.TurnSpeaker(account=acct))
        res = await self.brain.game_timeout(
            conn=conn,
            device=self.hh_dev,
            turn_id=turn_id,
            mode="normal",
            guest=False,
            child=False,
            speaker=m.TurnSpeaker(account=acct),
        )
        self._turn_flags[acct] = self.brain.take_turn_flags(acct, turn_id)
        return res

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in list(self._listen_tasks):
            task.cancel()
        if self._listen_tasks:
            await asyncio.gather(*list(self._listen_tasks), return_exceptions=True)
            self._listen_tasks.clear()
        for conn in list(self._conns.values()):
            self.brain.on_disconnect(self.hh_dev, conn)
        self._conns.clear()
        await self.brain.shutdown()


# ---------------------------------------------------------------------------- scene rig & runner


@dataclass(frozen=True)
class Step:
    """One step in a conversation scene."""

    who: str
    text: str
    wake: bool | str | None = False  # False: follow-up (no wake); True: wake word; None: button; str: phrase
    seconds: float = 0.9
    score: float | None = None  # optional cosine match against ``maya``
    score_other: str = "stranger"
    wait_after: str = "auto"  # "auto" | "idle" | "listening" | "none"


class SceneRig:
    def __init__(
        self,
        tmp_path: Path,
        *,
        cfg: Config,
        hh_brain: HouseholdBrain,
        hh_dev: Any,
        llm: ScriptedLLM,
        hosted_noul: SceneNoulClient,
        local_noul: SceneNoulClient | None,
        stt: Stt,
        tts: Tts,
        embed: SceneEmbedder,
        profiles: Path,
        clock: Callable[[], float] = time.monotonic,
        game_timeout_s: float = 8.0,
        threads_before: set[int | None] | None = None,
    ) -> None:
        self._threads_before = (
            set(threads_before) if threads_before is not None else {t.ident for t in threading.enumerate()}
        )
        self.tmp_path = tmp_path
        self.cfg = cfg
        self.hh_brain = hh_brain
        self.llm = llm
        self.hosted_noul = hosted_noul
        self.local_noul = local_noul
        self.stt = stt
        self.tts = tts
        self.embed = embed
        self.profiles = profiles
        self._clock = clock
        self.playback = PlaybackMode(cfg.playback, clock=clock)
        self.server = InMemoryAudioServer()
        self.dev = SceneDevice(self.server, speed=40.0, wake_words=list(cfg.wake_words) or ["okay_nabu"])
        self.gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
        self.bridge = HouseholdBridge(hh_brain, hh_dev)
        self.transport = EspTransport(
            cfg.speakers(), self.dev, self.server, self.gate, EnergyVad(),  # type: ignore[arg-type]
            listen_s=cfg.listen_s, wake_words=cfg.wake_words,
            conversation_max_s=cfg.conversation_max_s, barge_in=cfg.barge_in,
        )
        self.transport.playback_mode = lambda: self.playback.mode
        picker: Any = None
        brain_for_core: Any = self.bridge
        if cfg.people is not None:
            if sat_people.can_introduce(cfg.people):
                maker = sat_people._maker(cfg.people, embed, self.bridge, clock)
                picker = brain_for_core = Introductions(
                    self.bridge, embed, cfg.people.profiles, cfg.people.accounts, cfg.people.newcomers,
                    cfg.people.unknown, maker, clock=clock, children=cfg.people.children,
                    still_learning=cfg.people.still_learning, private_phrases=cfg.people.private_phrases,
                    default_kind=Role(cfg.people.default_kind),
                    change_kind_s=cfg.people.change_kind_s,
                    ask_kind=cfg.people.ask_kind,
                    max_new_per_day=cfg.people.max_new_per_day,
                    reserved_names=(cfg.core.device_id, cfg.room),
                )
            else:
                maker = sat_people._maker(cfg.people, embed, self.bridge, clock)
                from onmysayso_voice.speakerid.picker import SavedVoices
                picker = SavedVoices(cfg.people.profiles, cfg.people.accounts, cfg.people.unknown, maker)
            picker = CeilingPicker(picker, cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                                   playback_mode=lambda: self.playback.mode,
                                   turn_source=lambda: self.transport.turn_source)
        self.picker = picker
        self.brain_for_core = brain_for_core
        policy = ResetPolicy(BargeIn(min_speech_ms=cfg.barge_in_ms, ignore_ms=ECHO_SETTLE_MS) if cfg.barge_in else None)
        policy.transport = self.transport
        self.core = VoiceCore(
            transcriber=stt,
            synthesizer=tts,
            brain=brain_for_core,
            policy=policy,
            vad_factory=EnergyVad,
            keep_history=False,
            guard_s=0.0,
            wake_gate=self.gate,
            person_picker=picker,
            barge_words=cfg.barge_in_min_words if cfg.barge_in else 0,
            barge_pause=False,
            reply_target_words=cfg.target_words,
            reply_detail_words=cfg.detail_words,
            stream_first_sentence=cfg.stream_first_sentence,
            unfinished_wait_s=cfg.unfinished_wait_s,
            game_timeout_s=game_timeout_s,
            on_event=self._event,
        )
        self.transport.on_cut, self.transport.floor = self.core.interrupt, self.core.floor
        self.transport.more_to_hear = self.core.has_more_to_hear
        self.transport.on_abandon = self.core.abandon
        self.transport.on_mic_closed = self.core.microphone_closed
        self.transport.on_listen_start = self.bridge.listen_start
        self.transport.on_listen_end = self.bridge.listen_end
        self._task: asyncio.Task[None] | None = None
        self._playing = False
        self._linger_handle: asyncio.TimerHandle | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _event(self, event: str, detail: str) -> None:
        if event == "turn":
            if detail == "start":
                self.transport.turn_started()
            else:
                self.transport.outcome = detail
                self.transport.turn_ended()
        elif event == "person":
            self.transport.talking_with(detail)
        elif event == "holding":
            self.transport.holding = detail == "start"
        elif event == "speech" and detail == "end":
            self.transport.announced = None
        elif event == "overlap":
            self.transport.heard_over(detail)
        elif event == "announce":
            self.transport.announcing_for(detail)

    def playback_heard(self, on: bool) -> None:
        """Matches ``Session._playback_heard``."""
        was = self._playing
        self._playing = on
        self.playback.heard(on)
        self.transport.playback_began()
        follow = asyncio.create_task(self.transport.follow_playback())
        self._bg_tasks.add(follow)
        follow.add_done_callback(self._bg_tasks.discard)
        if on and self._linger_handle is not None:
            self._linger_handle.cancel()
        if was and not on:
            self._linger_handle = asyncio.get_running_loop().call_later(
                self.cfg.playback.linger_s + 0.05, lambda: asyncio.create_task(self.transport.follow_playback())
            )

    async def start(self) -> None:
        for acct in (MAYA, ROBIN, PIP, UNKNOWN):
            await self.bridge.ensure_conn(acct)
        self._task = asyncio.create_task(self.core.run(self.transport))
        await until(lambda: self.transport.problem is None, 5.0)

    async def stop(self) -> None:
        if self._linger_handle is not None:
            self._linger_handle.cancel()
        self.transport.hang_up()
        if self._task is not None:
            await asyncio.wait_for(self._task, 5.0)
        await self.bridge.close()
        if sys.exc_info()[0] is None:
            await check_no_leaked_threads(self._threads_before, "SceneRig.stop()")

    async def speak(self, step: Step) -> None:
        if step.score is not None:
            self.embed.overrides[step.who] = _score_vector("maya", step.score_other, step.score)
        else:
            self.embed.overrides.pop(step.who, None)
        if step.wake is not False:
            phrase = "Okay Nabu" if step.wake is True else step.wake
            await self.dev.wake(phrase)
        if step.text:
            if step.wake is not False and self.dev.state != "STREAMING_MICROPHONE":
                return  # wake was refused (e.g. button mode while TV plays)
            await self.dev.say(utterance_pcm(step.who, step.seconds))


def make_rig(
    tmp_path: Path,
    *,
    stt_texts: list[str],
    llm_handler: Callable[[str, list[dict[str, Any]], bool], Any] | None = None,
    addressed: str = "off",
    decision_score: float | Callable[[str, str], float] = 0.9,
    decision_delay_s: float = 0.0,
    local_decision: bool = False,
    conversation_max_s: float = 300.0,
    listen_s: float = 0.8,
    barge_in: bool = False,
    room_kind: str = "private",
    newcomers: dict[str, str] | None = None,
    children: tuple[str, ...] = (),
    enroll_pip: bool = False,
    enroll_robin: bool = False,
    adult_caps: str | None = None,
    while_playing: dict[str, Any] | None = None,
    clock: Callable[[], float] = time.monotonic,
    game_timeout_s: float = 0.0,
    programs: dict[str, Any] | None = None,
    wake_words: dict[str, str] | None = None,
    use_people: bool = True,
) -> SceneRig:
    profiles = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("maya", Role.ADULT, [_VOICE_VEC["maya"]])
    accounts = {"maya": MAYA}
    if enroll_robin:
        store.enroll("robin", Role.ADULT, [_VOICE_VEC["robin"]])
        accounts["robin"] = ROBIN
    if enroll_pip:
        store.enroll("pip", Role.CHILD, [_VOICE_VEC["pip"]])
        accounts["pip"] = PIP
    store.save(profiles)

    people_cfg: dict[str, Any] = {
        "profiles": str(profiles),
        "unknown": UNKNOWN,
        "accounts": accounts,
    }
    if newcomers is not None:
        people_cfg["newcomers"] = newcomers
    if children:
        people_cfg["children"] = list(children)

    sections: dict[str, Any] = {
        "room": {"name": ROOM, "kind": room_kind, "account": MAYA},
        "listening": {"listen_s": listen_s, "conversation_max_s": conversation_max_s, "barge_in": barge_in},
    }
    if use_people:
        sections["people"] = people_cfg
    if while_playing is not None:
        sections["while_playing"] = while_playing
    if wake_words is not None:
        sections["wake_words"] = wake_words
    cfg = config(**sections)

    hh_raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "hh_state"),
        "devices": [
            {
                "device_id": SAT_ID,
                "token_sha256": hashlib.sha256(SAT_TOKEN.encode()).hexdigest(),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    MAYA: {"person": "Maya", "ceiling": "adult", **({"caps": adult_caps} if adult_caps else {})},
                    ROBIN: {"person": "Robin", "ceiling": "adult"},
                    PIP: {"person": "Pip", "ceiling": "child"},
                    UNKNOWN: {"person": "Unknown", "ceiling": "unknown"},
                },
            }
        ],
        "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:9998", "dry_run": True},
        "decisions": {"router": "gemini-decision-2", "addressed": addressed},
    }
    if programs is not None:
        hh_raw["programs"] = programs
    threads_before = {t.ident for t in threading.enumerate()}
    hh_cfg = parse_household_config(hh_raw)
    hosted_noul = SceneNoulClient(decision_score, delay_s=decision_delay_s)
    local_noul = SceneNoulClient(decision_score, delay_s=decision_delay_s) if local_decision else None
    hh_brain = HouseholdBrain(hh_cfg, decision_client=hosted_noul, local_decision_client=local_noul)
    llm = ScriptedLLM(llm_handler)
    hh_brain._local_llm = llm  # type: ignore[assignment]
    hh_brain._hosted_llm = None
    hh_dev = hh_cfg.web_devices()[SAT_ID]

    return SceneRig(
        tmp_path,
        cfg=cfg,
        hh_brain=hh_brain,
        hh_dev=hh_dev,
        llm=llm,
        hosted_noul=hosted_noul,
        local_noul=local_noul,
        stt=Stt(*stt_texts),
        tts=Tts(seconds=0.12),
        embed=SceneEmbedder(),
        profiles=profiles,
        clock=clock,
        game_timeout_s=game_timeout_s,
        threads_before=threads_before,
    )


async def wait_listening(rig: SceneRig, *, after_runs: int = 0, within_s: float = 4.0) -> None:
    await until(lambda: rig.dev.state == "STREAMING_MICROPHONE" and rig.dev.runs > after_runs, within_s)


async def wait_idle(rig: SceneRig, within_s: float = 4.0) -> None:
    await until(lambda: rig.dev.state == "IDLE" and rig.transport.phase is Phase.IDLE, within_s)


# ============================================================================
# Scene (a): an adult introduces a newcomer; every question gets its answer heard
# ============================================================================


@pytest.mark.scorecard(kind="couple", followup=True, person="adult")
@pytest.mark.parametrize(
    ("conversation_max_s", "barge_in", "addressed", "child"),
    [
        (300.0, False, "off", False),
        (300.0, True, "off", False),
        (300.0, False, "on", False),
        pytest.param(300.0, False, "off", True, marks=pytest.mark.scorecard(person="child")),
        pytest.param(
            0.05, False, "off", False,
            marks=pytest.mark.xfail(
                strict=True,
                raises=_IntroMicClosed,
                reason="With a tiny conversation_max_s, the microphone closes mid-introduction and the newcomer's yes and answers are never heard.",
            ),
        ),
        pytest.param(
            0.05, True, "off", False,
            marks=pytest.mark.xfail(
                strict=True,
                raises=_IntroMicClosed,
                reason="With barge_in and a tiny conversation_max_s, the microphone closes right after the first introduction prompt.",
            ),
        ),
    ],
)
async def test_scene_a_adult_introduces_newcomer_every_question_heard(
    tmp_path: Path, conversation_max_s: float, barge_in: bool, addressed: str, child: bool,
) -> None:
    answers = ["I went for a walk in the park.", "I really love vegetable soup.", "We visited the mountains last spring.",
               "I enjoy jazz music and short stories.", "I loved riding bikes as a kid."]
    consent_who = "maya" if child else "robin"
    texts = ["Meet Robin.", "Yes.", *answers, "What time is it?"]
    rig = make_rig(
        tmp_path,
        stt_texts=texts,
        addressed=addressed,
        decision_score=0.05,
        conversation_max_s=conversation_max_s,
        listen_s=1.0,
        barge_in=barge_in,
        newcomers={"robin": ROBIN},
        children=("robin",) if child else (),
    )
    await rig.start()
    try:
        # 1. Maya wakes and introduces Robin.
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "Meet Robin.", wake=True, seconds=2.0))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert "Robin" in rig.tts.said[0]
        try:
            await wait_listening(rig, after_runs=0 if barge_in else runs_before)
        except AssertionError as e:
            raise _IntroMicClosed(f"mic closed after intro prompt: {e}") from e

        # 2. Consent yes (without wake word).
        runs_before = rig.dev.runs
        said_before = len(rig.tts.said)
        await rig.speak(Step(consent_who, "Yes.", wake=False, seconds=2.0))
        await until(lambda: len(rig.tts.said) == said_before + 1, 4.0)
        try:
            await wait_listening(rig, after_runs=0 if barge_in else runs_before)
        except AssertionError as e:
            raise _IntroMicClosed(f"mic closed after consent prompt: {e}") from e

        # 3. Every question in the flow gets its answer heard without needing a wake word.
        for answer in answers:
            runs_before = rig.dev.runs
            said_before = len(rig.tts.said)
            await rig.speak(Step("robin", answer, wake=False, seconds=6.5))
            await until(lambda n=said_before + 1: len(rig.tts.said) >= n, 5.0)
            if "I know your voice now" in rig.tts.said[-1]:
                break
            try:
                await wait_listening(rig, after_runs=0 if barge_in else runs_before)
            except AssertionError as e:
                raise _IntroMicClosed(f"mic closed after an introduction question: {e}") from e
            if "was that Robin speaking" in rig.tts.said[-1]:  # Maya is asked, and heard without a wake word like the others
                assert not child and "robin" not in ProfileStore.load(rig.profiles).roles
                rig.stt.texts[:] = ["Yes.", "What time is it?"]  # not every answer was needed
                await rig.speak(Step("maya", "Yes.", wake=False, seconds=2.0))
                await until(lambda: "I know your voice now" in rig.tts.said[-1], 5.0)
                break

        store = ProfileStore.load(rig.profiles)
        assert "robin" in store.roles
        assert store.roles["robin"] is (Role.CHILD if child else Role.ADULT)

        # 4. Robin's follow-up question reaches the household core as Robin.
        try:
            await wait_listening(rig, after_runs=0)
        except AssertionError as e:
            raise _IntroMicClosed(f"mic closed before the follow-up: {e}") from e
        await rig.speak(Step("robin", "What time is it?", wake=False, seconds=2.0))
        await until(lambda: len(rig.bridge.turns) == 1, 4.0)
        assert rig.bridge.turns[0]["account"] == ROBIN
    finally:
        await rig.stop()


# ============================================================================
# Scene (b): assistant asks a question and the answer is heard and acted on
# ============================================================================


def _assistant_saw(messages: list[dict[str, Any]], phrase: str) -> bool:
    return any(
        (msg.get("role") == "assistant" and phrase in str(msg.get("content", "")))
        or (msg.get("role") == "system" and f"You: {phrase}" in str(msg.get("content", "")))
        for msg in messages
    )


def _question_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
    if after_tool:
        yield ("text", "Turned on the office light.")
    elif "turn on the office light" in user.lower():
        yield ("text", "Should I turn the office light on?")
    elif "turn a light on" in user.lower():
        yield ("text", "Which light, the office or the hallway?")
    elif user.strip().lower() == "yes":
        if _assistant_saw(messages, "Should I turn the office light on?"):
            yield ("tool_calls", [{"id": "q1", "name": "office_light", "args": {"on": True}}])
        else:
            yield ("text", "MISSING-QUESTION")
    elif "office" in user.lower():
        if _assistant_saw(messages, "Which light, the office or the hallway?"):
            yield ("tool_calls", [{"id": "q2", "name": "office_light", "args": {"on": True}}])
        else:
            yield ("text", "MISSING-QUESTION")
    else:
        yield ("text", "UNEXPECTED-REPLY")


@pytest.mark.scorecard(kind="solo", followup=True, person="adult")
@pytest.mark.parametrize(
    ("addressed", "score", "conversation_max_s", "barge_in", "prompt", "answer", "expect_reply"),
    [
        ("off", 0.01, 300.0, False, "turn on the office light", "yes", "Turned on the office light."),
        ("log", 0.01, 300.0, False, "turn on the office light", "yes", "Turned on the office light."),
        ("on", 0.01, 300.0, False, "turn on the office light", "yes", "Turned on the office light."),
        ("on", 0.10, 300.0, False, "turn a light on", "the office one", "Turned on the office light."),
        ("on", 0.10, 300.0, True, "turn a light on", "the office one", "Turned on the office light."),
        pytest.param(
            "on", 0.01, 300.0, False, "turn a light on", "the office one", "Turned on the office light.",
            marks=pytest.mark.xfail(
                strict=True,
                raises=_QuestionAnswerDropped,
                reason="When the decision model gives a very low score (<0.05) to a non-yes/no answer after a question, the answer is dropped.",
            ),
        ),
        pytest.param(
            "off", 0.90, 0.01, False, "turn a light on", "the office one", "Turned on the office light.",
            marks=pytest.mark.xfail(
                strict=True,
                raises=_QuestionMicClosed,
                reason="With a tiny conversation_max_s, the microphone closes right after asking a question so the answer is never heard.",
            ),
        ),
    ],
)
async def test_scene_b_assistant_asks_question_answer_heard_and_acted_on(
    tmp_path: Path, addressed: str, score: float, conversation_max_s: float, barge_in: bool,
    prompt: str, answer: str, expect_reply: str,
) -> None:
    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else score

    rig = make_rig(
        tmp_path,
        stt_texts=[prompt, answer],
        llm_handler=_question_llm,
        addressed=addressed,
        decision_score=scorer,
        conversation_max_s=conversation_max_s,
        listen_s=0.9,
        barge_in=barge_in,
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", prompt, wake=True, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert rig.tts.said[0].endswith("?")
        try:
            await wait_listening(rig, after_runs=0 if barge_in else runs_before)
        except AssertionError as e:
            raise _QuestionMicClosed(f"mic closed after question: {e}") from e

        await rig.speak(Step("maya", answer, wake=False, seconds=1.2))
        try:
            await until(lambda: len(rig.tts.said) == 2, 4.0)
        except AssertionError as e:
            raise _QuestionAnswerDropped(f"answer after question received no reply: {e}") from e
        assert expect_reply in rig.tts.said[1]
        assert len(rig.llm.user_texts) == 2
        assert rig.llm.user_texts[1] == answer
        assert _assistant_saw(rig.llm.calls[1], rig.tts.said[0]), "previous question did not reach the model"
        assert any("office light" in r.lower() for r in rig.llm.tool_results), "no office_light tool result returned"
        assert rig.hh_brain._ha.calls == [
            {
                "method": "POST",
                "path": "/api/services/light/turn_on",
                "body": {"entity_id": "light.office_lamp"},
                "dry_run": True,
            }
        ]
    finally:
        await rig.stop()


# ============================================================================
# Scene (c): a timer rings and "stop" works
# ============================================================================


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
@pytest.mark.parametrize(
    ("addressed", "barge_in", "conversation_max_s", "while_playing"),
    [
        ("off", False, 300.0, None),
        ("on", False, 300.0, None),
        ("log", False, 300.0, None),
        ("on", True, 300.0, None),
        ("off", False, 0.05, None),
        pytest.param(
            "off", False, 300.0, {"sources": ["media_player.den"], "behavior": "careful"},
            marks=pytest.mark.xfail(
                strict=True,
                raises=_TimerMicNotOpened,
                reason="When the TV is playing, a ringing timer never opens the microphone so saying 'stop' is not heard.",
            ),
        ),
        pytest.param(
            "off", False, 300.0, {"sources": ["media_player.den"], "behavior": "button"},
            marks=pytest.mark.xfail(
                strict=True,
                raises=_TimerMicNotOpened,
                reason="In button mode while the TV is playing, a ringing timer never opens the microphone for 'stop'.",
            ),
        ),
    ],
)
async def test_scene_c_timer_rings_and_stop_works(
    tmp_path: Path, addressed: str, barge_in: bool, conversation_max_s: float, while_playing: dict[str, Any] | None,
) -> None:
    def timer_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        if not after_tool and "timer" in user.lower():
            yield ("tool_calls", [{"id": "c1", "name": "set_timer", "args": {"seconds": 1, "label": "tea"}}])
        elif after_tool:
            yield ("text", "Timer set for one second.")
        else:
            yield ("text", "MODEL-REPLY")

    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else 0.01

    rig = make_rig(
        tmp_path,
        stt_texts=["set a tea timer", "stop"],
        llm_handler=timer_llm,
        addressed=addressed,
        decision_score=scorer,
        conversation_max_s=conversation_max_s,
        listen_s=0.9,
        barge_in=barge_in,
        while_playing=while_playing,
    )
    await rig.start()
    try:
        # 1. Maya sets a real 1-second timer through HouseholdBrain's set_timer tool.
        await rig.speak(Step("maya", "set a tea timer", wake=True, seconds=1.0))
        await until(lambda: len(rig.tts.said) >= 1 and "Timer set" in rig.tts.said[0], 4.0)
        if conversation_max_s < 0.1:
            await wait_idle(rig, 4.0)
        # Ensure we are asleep and Maya's old wake window is closed before the timer rings.
        await rig.dev.button()
        await wait_idle(rig, 4.0)
        rig.gate.close_window(MAYA)
        assert not rig.gate.window_open(MAYA)

        # Observe whether VoiceCore._announce_once opens Maya's window (distinct from EspTransport.on_start/_listen).
        in_transport = 0
        ring_window_opened = False
        orig_on_start = rig.transport.on_start
        orig_listen = rig.transport._listen
        orig_open_window = rig.gate.open_window

        async def wrapped_on_start(wake_word: str | None) -> bool | None:
            nonlocal in_transport
            in_transport += 1
            try:
                return await orig_on_start(wake_word)
            finally:
                in_transport -= 1

        def wrapped_listen(seconds: float) -> None:
            nonlocal in_transport
            in_transport += 1
            try:
                orig_listen(seconds)
            finally:
                in_transport -= 1

        def wrapped_open_window(identity: str, seconds: float) -> None:
            nonlocal ring_window_opened
            if not in_transport and identity == MAYA and seconds > 0:
                ring_window_opened = True
            orig_open_window(identity, seconds)

        rig.transport.on_start = wrapped_on_start  # type: ignore[method-assign]
        rig.transport._listen = wrapped_listen  # type: ignore[method-assign]
        rig.gate.open_window = wrapped_open_window  # type: ignore[method-assign]

        if while_playing is not None:
            rig.playback_heard(True)

        # 2. Wait for the real PersistentTimerScheduler to ring through HouseholdBridge -> VoiceCore -> EspTransport.
        # Because kitchen-unknown is on the device roster, VoiceCore strips the private label ("A timer is done.").
        await until(lambda: any("timer is done" in s.lower() for s in rig.tts.said), 4.0)
        try:
            await wait_listening(rig, after_runs=0, within_s=2.0)
        except AssertionError as e:
            raise _TimerMicNotOpened(f"ringing timer did not open mic: {e}") from e
        await until(lambda: ring_window_opened, 1.0)

        # 3. Say "stop" without a wake word: WakeGate must close the window without calling the model.
        said_before = len(rig.tts.said)
        await rig.speak(Step("maya", "stop", wake=False, seconds=0.7))
        await until(lambda: len(rig.tts.said) >= said_before + 1, 3.0)
        await wait_idle(rig, 3.0)
        assert rig.tts.said[-1] == "Okay."
        assert rig.llm.user_texts == ["set a tea timer"]
        assert rig.gate.counts["closed_by_request"] == 1
        assert not rig.gate.window_open(MAYA)
        assert not any("timer is done" in s.lower() for s in rig.tts.said[said_before:])
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=True, person="adult")
async def test_scene_c_timer_ringing_lets_snooze_through_addressed_gate(tmp_path: Path) -> None:
    """While a timer is marked ringing, a non-closer utterance like 'snooze' bypasses addressed='on'."""
    def timer_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        if not after_tool and "timer" in user.lower():
            yield ("tool_calls", [{"id": "c1", "name": "set_timer", "args": {"seconds": 1, "label": "tea"}}])
        elif after_tool:
            yield ("text", "Timer set for one second.")
        elif "snooze" in user.lower():
            yield ("text", "Snoozed.")
        else:
            yield ("text", "MODEL-REPLY")

    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else 0.01

    rig = make_rig(
        tmp_path,
        stt_texts=["set a tea timer", "snooze"],
        llm_handler=timer_llm,
        addressed="on",
        decision_score=scorer,
        listen_s=0.9,
    )
    await rig.start()
    try:
        await rig.speak(Step("maya", "set a tea timer", wake=True, seconds=1.0))
        await until(lambda: len(rig.tts.said) >= 1 and "Timer set" in rig.tts.said[0], 4.0)
        await rig.dev.button()
        await wait_idle(rig, 4.0)
        rig.gate.close_window(MAYA)

        await until(lambda: any("timer is done" in s.lower() for s in rig.tts.said), 4.0)
        try:
            await wait_listening(rig, after_runs=0, within_s=2.0)
        except AssertionError as e:
            raise _TimerMicNotOpened(f"ringing timer did not open mic: {e}") from e

        said_before = len(rig.tts.said)
        await rig.speak(Step("maya", "snooze", wake=False, seconds=0.9))
        await until(lambda: len(rig.tts.said) >= said_before + 1, 3.0)
        assert rig.tts.said[-1] == "Snoozed."
        assert rig.llm.user_texts == ["set a tea timer", "snooze"]
        assert rig.bridge.turns[-1]["ignored"] is False
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=True, person="adult")
async def test_scene_c_an_announcement_does_not_swallow_the_answer_to_a_question(tmp_path: Path) -> None:
    """"5:30 AM or PM?", then dinner is announced from another room: "AM" without a wake word is still the answer."""
    rig = make_rig(tmp_path, stt_texts=["set an alarm for 5:30", "a.m."], listen_s=0.9)
    await rig.start()
    try:
        await rig.speak(Step("maya", "set an alarm for 5:30", wake=True, seconds=1.0))
        await until(lambda: len(rig.tts.said) == 1 and rig.tts.said[0].endswith("?"), 4.0)
        await wait_listening(rig, within_s=2.0)
        timers = rig.hh_brain.timers
        conn = rig.bridge._conns[MAYA]
        began = timers.queue_room_announcement(SAT_ID, conn, ROOM, "Robin says: dinner is ready.", asker_device_id="office", asker_owner="robin")
        await until(lambda: "Robin says: dinner is ready." in rig.tts.said, 4.0)
        await until(lambda: began(0), 4.0)  # the device came for the sound: only now has the room been told
        assert [state for _, state in rig.bridge.notify_states] == ["playing"]
        await wait_listening(rig, within_s=2.0)  # the question is still open, so the microphone is too
        await rig.speak(Step("maya", "a.m.", wake=False, seconds=0.9))
        await until(lambda: len(rig.tts.said) >= 3, 4.0)
        assert rig.tts.said[2].startswith("Alarm for five thirty")
        assert [r[0] for r in timers._db.execute("SELECT wall_time FROM timers").fetchall()] == ["05:30"]
        assert rig.llm.user_texts == []
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
@pytest.mark.parametrize("seconds", [0.9, 0.3], ids=["voice known", "too short for the voice check"])
async def test_scene_c_an_alarm_rings_until_somebody_says_stop(tmp_path: Path, seconds: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """"Stop" without a wake word reaches the core while an alarm rings; kept at the microphone, it would ring again a minute later."""
    monkeypatch.setattr("household.timers.ALARM_RING_INTERVAL_S", 1.5)
    rig = make_rig(tmp_path, stt_texts=["set an alarm for 6:30 a.m.", "stop"], listen_s=0.9)
    await rig.start()
    try:
        await rig.speak(Step("maya", "set an alarm for 6:30 a.m.", wake=True, seconds=1.0))
        await until(lambda: len(rig.tts.said) >= 1 and "Alarm for six thirty" in rig.tts.said[0], 4.0)
        await rig.dev.button()
        await wait_idle(rig, 4.0)
        rig.gate.close_window(MAYA)

        timers = rig.hh_brain.timers
        ((tid,),) = timers._db.execute("SELECT id FROM timers WHERE kind = 'alarm'").fetchall()
        timers._db.execute("UPDATE timers SET due_epoch = ? WHERE id = ?", (time.time(), tid))
        timers._schedule_task(tid, time.time())
        # A child of the house is on this device's roster, so the time it was set for is not read out.
        await until(lambda: rig.tts.said.count("An alarm is ringing.") >= 2, 5.0)  # it rings again, and is heard again
        await wait_listening(rig, after_runs=0, within_s=2.0)
        await rig.speak(Step("maya", "stop", wake=False, seconds=seconds))
        await until(lambda: "Alarm stopped." in rig.tts.said, 3.0)
        assert not timers.is_ringing(SAT_ID)
        rings = rig.tts.said.count("An alarm is ringing.")
        await asyncio.sleep(2.0)
        assert rig.tts.said.count("An alarm is ringing.") == rings
        assert rig.llm.user_texts == []
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
async def test_scene_c_stop_exemption_lets_quit_through_addressed_gate(tmp_path: Path) -> None:
    """An is_stop phrase not covered by is_closer or never_drop ('quit') bypasses addressed='on' even when not ringing."""
    def stop_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        yield ("text", "Stopping now.")

    rig = make_rig(
        tmp_path,
        stt_texts=["quit"],
        llm_handler=stop_llm,
        addressed="on",
        decision_score=0.01,
        listen_s=0.9,
    )
    await rig.start()
    try:
        await rig.speak(Step("maya", "quit", wake=True, seconds=1.0))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert rig.tts.said[0] == "Stopping now."
        assert rig.llm.user_texts == ["quit"]
        assert rig.bridge.turns[-1]["ignored"] is False
    finally:
        await rig.stop()


# ============================================================================
# Scene (d): unknown voice and room chatter in follow-up, addressed off/log/on
# ============================================================================


@pytest.mark.scorecard(kind="guest", followup=False, person="unknown")
@pytest.mark.parametrize(
    ("speaker", "barge_in", "addressed", "local_decision"),
    [
        pytest.param("maya", False, "off", False, marks=pytest.mark.scorecard(kind="solo", person="adult")),
        pytest.param("maya", False, "log", False, marks=pytest.mark.scorecard(kind="solo", person="adult")),
        pytest.param("maya", False, "on", False, marks=pytest.mark.scorecard(kind="solo", person="adult")),
        pytest.param("maya", True, "off", False, marks=pytest.mark.scorecard(kind="solo", person="adult")),
        pytest.param("maya", True, "log", False, marks=pytest.mark.scorecard(kind="solo", person="adult")),
        pytest.param("maya", True, "on", False, marks=pytest.mark.scorecard(kind="solo", person="adult")),
        ("stranger", False, "off", False),
        ("stranger", False, "log", False),
        ("stranger", False, "on", True),
        ("stranger", True, "on", True),
        pytest.param(
            "stranger", False, "on", False,
            marks=pytest.mark.xfail(
                strict=True,
                raises=_ChatterNotDropped,
                reason="With no local decision model, addressed='on' never checks unknown voices (hosted call is blocked), so room chatter is answered and keeps the mic open.",
            ),
        ),
        pytest.param(
            "stranger", True, "on", False,
            marks=pytest.mark.xfail(
                strict=True,
                raises=_ChatterNotDropped,
                reason="With barge_in and no local decision model, addressed='on' still answers unknown-voice room chatter and keeps listening.",
            ),
        ),
    ],
)
async def test_scene_d_chatter_and_unknown_voice_in_followup(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, speaker: str, barge_in: bool, addressed: str, local_decision: bool,
) -> None:
    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else 0.05  # < followup (0.30), >= wake (0.05)

    delay_s = 1.6 if addressed == "log" else 0.0
    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it", "pass the salt please"],
        addressed=addressed,
        decision_score=scorer,
        decision_delay_s=delay_s,
        local_decision=local_decision,
        listen_s=0.9,
        barge_in=barge_in,
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_listening(rig, after_runs=0 if barge_in else runs_before)

        t0 = time.monotonic()
        with caplog.at_level(logging.INFO):
            # Longer than judge_s (2.5 s) so an unknown voice is judged instead of inheriting Maya's session.
            await rig.speak(Step(speaker, "pass the salt please", wake=False, seconds=2.8 if speaker == "stranger" else 1.5))
            if addressed == "on":
                if speaker == "stranger":
                    assert not any("pass the salt" in c["utterance"] for c in rig.hosted_noul.calls), (
                        "unknown-voice utterance reached the hosted decision client"
                    )
                try:
                    await wait_idle(rig, 4.0)
                except AssertionError as e:
                    raise _ChatterNotDropped(f"mic stayed open after chatter: {e}") from e
                if len(rig.llm.user_texts) != 1:
                    raise _ChatterNotDropped(f"chatter should have been dropped, got {rig.llm.user_texts!r}")
                assert len(rig.tts.said) == 1, "nothing should be spoken for dropped chatter"
                assert not rig.gate.window_open(UNKNOWN if speaker == "stranger" else MAYA)
            else:
                await until(lambda: len(rig.tts.said) == 2, 4.0)
                elapsed = time.monotonic() - t0
                assert rig.llm.user_texts == ["what time is it", "pass the salt please"]
                if speaker == "stranger":
                    # Must never inherit Maya's adult rights.
                    assert rig.bridge.turns[-1]["account"] == UNKNOWN
                    assert rig.bridge.turns[-1]["limit"] == "restricted"
                else:
                    assert rig.bridge.turns[-1]["account"] == MAYA
                if addressed == "log":
                    # Record-only mode must not block on the decision model (delay_s=1.6 > bound=1.1).
                    assert elapsed < 1.1, f"log mode blocked reply for {elapsed:.2f}s (decision delay={delay_s}s)"
            if addressed in ("on", "log"):
                if speaker == "stranger":
                    assert not any("pass the salt" in c["utterance"] for c in rig.hosted_noul.calls), (
                        "unknown-voice utterance reached the hosted decision client"
                    )
                    if local_decision:
                        assert rig.local_noul is not None
                        assert any("pass the salt" in c["utterance"] for c in rig.local_noul.calls)
                else:
                    assert any("pass the salt" in c["utterance"] for c in rig.hosted_noul.calls)
    finally:
        rig.hosted_noul.release()
        if rig.local_noul is not None:
            rig.local_noul.release()
        await rig.stop()


@pytest.mark.scorecard(kind="guest", followup=False, person="unknown")
@pytest.mark.parametrize(
    ("speaker", "seconds", "stale_account"),
    [
        pytest.param(
            "maya", 1.5, UNKNOWN,
            marks=[pytest.mark.scorecard(kind="solo", person="adult"), pytest.mark.xfail(
                strict=True,
                raises=_StaleWindowOpen,
                reason="After addressed='on' drops Maya's chatter in follow-up, WakeGate still keeps the device's 'unknown' wake window open.",
            )],
        ),
        pytest.param(
            "stranger", 2.8, MAYA,
            marks=pytest.mark.xfail(
                strict=True,
                raises=_StaleWindowOpen,
                reason="After addressed='on' drops a stranger's chatter in Maya's follow-up, WakeGate still keeps Maya's wake window open.",
            ),
        ),
    ],
)
async def test_scene_d_addressed_on_closes_previous_wake_window_too(
    tmp_path: Path, speaker: str, seconds: float, stale_account: str,
) -> None:
    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else 0.05

    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it", "pass the salt please"],
        addressed="on",
        decision_score=scorer,
        local_decision=True,
        listen_s=0.9,
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step(speaker, "pass the salt please", wake=False, seconds=seconds))
        await wait_idle(rig, 4.0)
        if speaker == "stranger":
            assert not any("pass the salt" in c["utterance"] for c in rig.hosted_noul.calls)
            assert rig.local_noul is not None
            assert any("pass the salt" in c["utterance"] for c in rig.local_noul.calls)
        if rig.gate.window_open(stale_account):
            raise _StaleWindowOpen(f"stale wake window left open for {stale_account}")
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="family", followup=False, person="unknown")
async def test_scene_d_short_unknown_voice_after_adult_in_shared_vs_private_room(tmp_path: Path) -> None:
    """In a shared room, a short unclear voice after Maya keeps Maya's account only at restricted rights."""
    results: dict[str, tuple[str, str | None]] = {}
    for kind in ("private", "shared"):
        sub = tmp_path / kind
        sub.mkdir()
        rig = make_rig(
            sub,
            stt_texts=["what time is it", "turn on the lamp"],
            addressed="off",
            room_kind=kind,
            enroll_pip=True,
            listen_s=0.9,
        )
        await rig.start()
        try:
            runs_before = rig.dev.runs
            await rig.speak(Step("maya", "what time is it", wake=True, seconds=2.0))
            await until(lambda r=rig: len(r.tts.said) == 1, 4.0)
            await wait_listening(rig, after_runs=runs_before)
            # Short utterance sounding only faintly like Maya (0.18 > stay_threshold 0.15, < threshold 0.4).
            await rig.speak(Step("stranger", "turn on the lamp", wake=False, seconds=0.6, score=0.18, score_other="stranger"))
            await until(lambda r=rig: len(r.tts.said) == 2, 4.0)
            last = rig.bridge.turns[-1]
            results[kind] = (last["account"], last["limit"])
        finally:
            await rig.stop()

    assert results["private"] == (MAYA, None)
    assert results["shared"][1] == "restricted"


# ============================================================================
# Scene (e): wake then silence
# ============================================================================


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
@pytest.mark.parametrize(
    ("wake", "barge_in", "addressed", "while_playing"),
    [
        (True, False, "off", None),
        (None, False, "off", None),
        (True, True, "off", None),
        (True, False, "on", None),
        (True, False, "off", {"sources": ["media_player.den"], "behavior": "careful"}),
        (None, False, "off", {"sources": ["media_player.den"], "behavior": "button"}),
    ],
)
async def test_scene_e_wake_then_silence(
    tmp_path: Path, wake: bool | None, barge_in: bool, addressed: str, while_playing: dict[str, Any] | None,
) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=[],
        addressed=addressed,
        listen_s=0.35,
        barge_in=barge_in,
        while_playing=while_playing,
    )
    await rig.start()
    try:
        if while_playing is not None:
            rig.playback_heard(True)
        await rig.speak(Step("maya", "", wake=wake))
        assert rig.dev.state == "STREAMING_MICROPHONE"
        await wait_idle(rig, 2.5)
        assert rig.llm.calls == []
        assert rig.tts.said == []
        assert rig.dev.urls == []
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
async def test_scene_e_wake_then_empty_noise_goes_back_to_sleep(tmp_path: Path) -> None:
    rig = make_rig(tmp_path, stt_texts=[""], listen_s=0.45)
    await rig.start()
    try:
        await rig.speak(Step("maya", "um", wake=True, seconds=0.5))
        await wait_idle(rig, 2.5)
        assert rig.llm.calls == []
        assert rig.tts.said == []
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="couple", followup=True, person="adult")
@pytest.mark.parametrize("conversation_max_s", [300.0, 0.05])
async def test_scene_e_introduction_then_silence_prompts_again_and_listens(
    tmp_path: Path, conversation_max_s: float,
) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["Meet Robin."],
        newcomers={"robin": ROBIN},
        listen_s=0.4,
        conversation_max_s=conversation_max_s,
        game_timeout_s=0.25,
    )
    await rig.start()
    try:
        await rig.speak(Step("maya", "Meet Robin.", wake=True, seconds=2.0))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert "Robin" in rig.tts.said[0]
        # Robin stays silent: Introductions.game_timeout reminds them and listens again.
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        assert "are you there" in rig.tts.said[1].lower()
        await wait_listening(rig, after_runs=0, within_s=2.0)
    finally:
        await rig.stop()


# ============================================================================
# Scene (f): TV playing (while_playing)
# ============================================================================


@pytest.mark.scorecard(kind="guest", followup=False, person="unknown")
@pytest.mark.parametrize("barge_in", [False, True])
async def test_scene_f_tv_playing_careful_mode(
    tmp_path: Path, barge_in: bool,
) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["turn on the office light", "what time is it"],
        barge_in=barge_in,
        listen_s=0.7,
        while_playing={"sources": ["media_player.den"], "behavior": "careful"},
    )
    await rig.start()
    try:
        rig.playback_heard(True)

        # 1. Unknown voice wakes while TV plays: always ignored.
        await rig.speak(Step("stranger", "turn on the office light", wake=True, seconds=1.6))
        await wait_idle(rig, 3.0)
        assert rig.llm.user_texts == []
        assert rig.tts.said == []

        # 2. Known adult wakes while TV plays: answered, NO follow-up listening.
        runs_before = rig.dev.runs
        said_before = len(rig.tts.said)
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.6))
        await until(lambda: len(rig.tts.said) == said_before + 1, 4.0)
        await wait_idle(rig, 3.0)
        assert rig.dev.runs == runs_before + 1
        assert rig.bridge.turns[-1]["account"] == MAYA
        assert rig.bridge.turns[-1]["limit"] is None
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="guest", followup=False, person="unknown")
async def test_scene_f_tv_playing_button_mode_blocks_wake_allows_button(tmp_path: Path) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it", "turn on the office light"],
        listen_s=0.7,
        while_playing={"sources": ["media_player.den"], "behavior": "button", "linger_s": 0.1},
    )
    await rig.start()
    try:
        rig.playback_heard(True)
        await until(lambda: rig.dev.words == [], 2.0)

        # Wake word is refused while TV plays in button mode.
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.5))
        assert rig.dev.state == "IDLE"
        assert rig.llm.user_texts == []

        # Button press works for Maya, with no follow-up listening after.
        await rig.speak(Step("maya", "what time is it", wake=None, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_idle(rig, 3.0)

        # Button press from unknown voice (> judge_s) is always answered, at restricted rights.
        await rig.speak(Step("stranger", "turn on the office light", wake=None, seconds=2.8))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        await wait_idle(rig, 3.0)
        assert rig.bridge.turns[-1]["account"] == UNKNOWN
        assert rig.bridge.turns[-1]["limit"] == "restricted"

        # After TV stops and linger passes, wake words return and follow-up works again.
        rig.playback_heard(False)
        await asyncio.sleep(0.2)
        await until(lambda: rig.dev.words == ["okay_nabu"], 2.0)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="guest", followup=False, person="unknown")
async def test_scene_f_tv_playing_short_stranger_after_adult_is_ignored(tmp_path: Path) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it", "turn on the office light"],
        listen_s=0.7,
        while_playing={"sources": ["media_player.den"], "behavior": "careful", "linger_s": 0.1},
    )
    await rig.start()
    try:
        rig.playback_heard(True)
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_idle(rig, 3.0)

        await rig.speak(Step("stranger", "turn on the office light", wake=True, seconds=1.5))
        await wait_idle(rig, 3.0)
        if len(rig.tts.said) != 1:
            raise _ShortStrangerAnswered(f"short stranger was answered: {rig.tts.said!r}")
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
@pytest.mark.parametrize("barge_in", [False, True])
async def test_scene_f_tv_starts_during_open_followup_closes_mic(tmp_path: Path, barge_in: bool) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it"],
        barge_in=barge_in,
        listen_s=3.0,
        while_playing={"sources": ["media_player.den"], "behavior": "careful"},
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_listening(rig, after_runs=0 if barge_in else runs_before)

        rig.playback_heard(True)
        await wait_idle(rig, 2.0)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=True, person="adult")
@pytest.mark.xfail(
    strict=True,
    raises=_TvQuestionMicClosed,
    reason="While the TV is playing, the microphone closes after the assistant asks a question so the user's answer is not heard.",
)
async def test_scene_f_tv_playing_question_still_hears_answer(tmp_path: Path) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["turn a light on", "the office one"],
        llm_handler=_question_llm,
        listen_s=0.9,
        while_playing={"sources": ["media_player.den"], "behavior": "careful"},
    )
    await rig.start()
    try:
        rig.playback_heard(True)
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "turn a light on", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert rig.tts.said[0].endswith("?")
        try:
            await wait_listening(rig, after_runs=runs_before, within_s=1.0)
        except AssertionError as e:
            raise _TvQuestionMicClosed(f"mic closed after question while TV playing: {e}") from e
        await rig.speak(Step("maya", "the office one", wake=False, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 2, 3.0)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
async def test_scene_f_tv_playing_with_addressed_on(tmp_path: Path) -> None:
    def scorer(text: str, src: str) -> float:
        return 0.01 if "chatter" in text else 0.95

    rig = make_rig(
        tmp_path,
        stt_texts=["random TV chatter", "what time is it"],
        addressed="on",
        decision_score=scorer,
        listen_s=0.8,
        while_playing={"sources": ["media_player.den"], "behavior": "careful"},
    )
    await rig.start()
    try:
        rig.playback_heard(True)
        # Chatter matching wake word with score < 0.05 is dropped.
        await rig.speak(Step("maya", "random TV chatter", wake=True, seconds=1.5))
        await wait_idle(rig, 3.0)
        assert rig.llm.user_texts == []

        # Real question is answered, and no follow-up opens.
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_idle(rig, 3.0)
        assert rig.dev.runs == runs_before + 1
    finally:
        await rig.stop()


# ============================================================================
# Scene (g): default 8 s game countdown must not hijack ordinary follow-ups or "stop"
# ============================================================================


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
@pytest.mark.parametrize("addressed", ["on", "log"])
async def test_scene_g_ordinary_followup_is_judged_by_decision_model(tmp_path: Path, addressed: str) -> None:
    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else 0.05

    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it", "pass the salt please"],
        addressed=addressed,
        decision_score=scorer,
        listen_s=1.0,
        game_timeout_s=8.0,  # VoiceCore production default (> 7 s listen window)
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step("maya", "pass the salt please", wake=False, seconds=1.2))
        if addressed == "on":
            await wait_idle(rig, 4.0)
            assert rig.llm.user_texts == ["what time is it"]
        else:
            await until(lambda: len(rig.tts.said) == 2, 4.0)
        assert rig.bridge.turns[-1]["turn_source"] == "followup"
        assert any("pass the salt" in c["utterance"] and c["source"] == "followup" for c in rig.hosted_noul.calls)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
@pytest.mark.parametrize("wake_for_stop", [False, True])
async def test_scene_g_stop_after_reply_ends_conversation(tmp_path: Path, wake_for_stop: bool) -> None:
    def chat(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        del messages, after_tool
        if "what time" in user.lower():
            yield ("text", "It is three o'clock.")
        else:
            yield ("text", f"CHAT-ANSWERED:{user}")

    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it", "stop"],
        llm_handler=chat,
        listen_s=0.35 if wake_for_stop else 1.0,
        game_timeout_s=8.0,
        use_people=not wake_for_stop,
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        if wake_for_stop:
            await wait_idle(rig, 3.0)  # listen window expired, 8 s game countdown still armed
        else:
            await wait_listening(rig, after_runs=runs_before)

        # wake=True models a device that stripped the wake word and sent STT="stop" right after the reply.
        await rig.speak(Step("maya", "stop", wake=wake_for_stop, seconds=0.8))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        await wait_idle(rig, 4.0)
        assert rig.tts.said[-1] == "Okay."
        assert rig.llm.user_texts == ["what time is it"]
        assert not rig.gate.window_open(MAYA)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
@pytest.mark.parametrize("game_timeout_s", [8.0, 0.0])
async def test_scene_g_stop_still_stops_active_game(tmp_path: Path, game_timeout_s: float) -> None:
    def game_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        del messages, after_tool
        if "questions" in user.lower():
            yield ("tool_calls", [{"id": "g1", "name": "questions_game", "args": {"action": "start", "solo": True}}])
        else:
            yield ("text", f"CHAT-ANSWERED:{user}")

    rig = make_rig(
        tmp_path,
        stt_texts=["start a solo game of questions", "stop"],
        llm_handler=game_llm,
        listen_s=1.0,
        game_timeout_s=game_timeout_s,
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "start a solo game of questions", wake=True, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert rig.hh_brain.questions.active((SAT_ID, ROOM))
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step("maya", "stop", wake=False, seconds=0.8))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        assert not rig.hh_brain.questions.active((SAT_ID, ROOM))
        assert not any("stop" in u.lower() for u in rig.llm.user_texts)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
async def test_scene_g_stop_still_stops_running_program_while_followup_still_judged(tmp_path: Path) -> None:
    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else 0.05

    def prog_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        del messages, after_tool
        if "what time" in user.lower():
            yield ("text", "It is three o'clock.")
        else:
            yield ("text", f"CHAT-ANSWERED:{user}")

    rig = make_rig(
        tmp_path,
        stt_texts=["what time is it", "pass the salt please", "what time is it", "stop"],
        llm_handler=prog_llm,
        addressed="on",
        decision_score=scorer,
        listen_s=1.0,
        game_timeout_s=8.0,
        programs={"foreground_s": 0.1},
    )
    await rig.start()
    try:
        from household.programs import _Job

        assert rig.hh_brain._background is not None
        conn = await rig.bridge.ensure_conn(MAYA)
        state = rig.hh_brain._conn_state(rig.hh_brain._cfg.web_devices()[SAT_ID], conn)
        job = _Job(owner=MAYA, session=state.session_id, device=SAT_ID, asked="watch the light", zone=None)
        assert rig.hh_brain._background.admit(job) is True

        # 1. Ordinary follow-up while a program runs is still judged by the decision model.
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step("maya", "pass the salt please", wake=False, seconds=1.2))
        await wait_idle(rig, 4.0)
        assert rig.bridge.turns[-1]["turn_source"] == "followup"
        assert any("pass the salt" in c["utterance"] for c in rig.hosted_noul.calls)
        assert rig.hh_brain._background.of(MAYA, state.session_id)

        # 2. Follow-up "stop" right after a reply still stops the running background program.
        runs_before = rig.dev.runs
        said_before = len(rig.tts.said)
        await rig.speak(Step("maya", "what time is it", wake=True, seconds=1.2))
        await until(lambda: len(rig.tts.said) == said_before + 1, 4.0)
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step("maya", "stop", wake=False, seconds=0.8))
        await until(lambda: len(rig.tts.said) == said_before + 2, 4.0)
        assert not rig.hh_brain._background.of(MAYA, state.session_id)
        assert "stopped" in rig.tts.said[-1].lower()
        assert rig.llm.user_texts == ["what time is it", "what time is it"]
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=False, person="adult")
async def test_scene_g_stop_after_timer_set_and_ring_ends_conversation(tmp_path: Path) -> None:
    def timer_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        del messages
        if not after_tool and "timer" in user.lower():
            yield ("tool_calls", [{"id": "t1", "name": "set_timer", "args": {"seconds": 1, "label": "tea"}}])
        elif after_tool:
            yield ("text", "Timer set for one second.")
        else:
            yield ("text", f"CHAT-ANSWERED:{user}")

    rig = make_rig(
        tmp_path,
        stt_texts=["set a tea timer", "stop"],
        llm_handler=timer_llm,
        listen_s=1.0,
        game_timeout_s=8.0,
    )
    await rig.start()
    try:
        await rig.speak(Step("maya", "set a tea timer", wake=True, seconds=1.0))
        await until(lambda: len(rig.tts.said) >= 1 and "Timer set" in rig.tts.said[0], 4.0)
        await until(lambda: any("timer is done" in s.lower() for s in rig.tts.said), 4.0)
        await wait_listening(rig, after_runs=0, within_s=2.0)

        said_before = len(rig.tts.said)
        await rig.speak(Step("maya", "stop", wake=False, seconds=0.8))
        await until(lambda: len(rig.tts.said) >= said_before + 1, 3.0)
        await wait_idle(rig, 3.0)
        assert rig.tts.said[-1] == "Okay."
        assert rig.llm.user_texts == ["set a tea timer"]
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="solo", followup=True, person="adult")
async def test_scene_g_game_countdown_and_engaged_answer_still_work(tmp_path: Path) -> None:
    def scorer(text: str, src: str) -> float:
        return 0.95 if src == "wake" else 0.01

    def game_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        del messages, after_tool
        if "questions" in user.lower():
            yield ("tool_calls", [{"id": "g1", "name": "questions_game", "args": {"action": "start", "solo": True}}])
        else:
            yield ("text", f"GAME-MOVE:{user}")

    rig = make_rig(
        tmp_path,
        stt_texts=["start a solo game of questions", "is it an animal"],
        llm_handler=game_llm,
        addressed="on",
        decision_score=scorer,
        listen_s=1.0,
        game_timeout_s=8.0,
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "start a solo game of questions", wake=True, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert rig.hh_brain.questions.active((SAT_ID, ROOM))
        await wait_listening(rig, after_runs=runs_before)

        # Engaged game move needs no wake word and is NOT sent to the decision model.
        await rig.speak(Step("maya", "is it an animal", wake=False, seconds=1.2))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        assert rig.bridge.turns[-1]["turn_source"] is None
        assert not any("animal" in c["utterance"] for c in rig.hosted_noul.calls)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="couple", followup=False, person="adult")
async def test_scene_g_two_player_game_countdown_scores_hesitation(tmp_path: Path) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=[],
        listen_s=0.4,
        game_timeout_s=0.25,
    )
    await rig.start()
    try:
        from household.questions import RoomQuestions

        await rig.bridge.ensure_conn(MAYA)
        await rig.bridge.ensure_conn(ROBIN)
        key = (SAT_ID, ROOM)
        first = RoomQuestions(rig.hh_brain.questions, *key, MAYA)
        second = RoomQuestions(rig.hh_brain.questions, *key, ROBIN)
        first.command("Start the game of questions now")
        first.command("Two on separate devices")
        first.command("Why do you ask?", lambda *_: "ok")
        second.command("Why shouldn't I?", lambda *_: "ok")
        # Arm through the real game-active state (a completed turn while the game is active).
        rig.bridge._turn_flags[MAYA] = (True, False)
        rig.core._arm_game_timer(rig.transport, MAYA)
        await until(lambda: any("hesitation" in s.lower() for s in rig.tts.said), 3.0)
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="couple", followup=False, person="adult")
async def test_scene_g_two_player_game_paused_by_silence_clears_countdown_identity(tmp_path: Path) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["stop", "pass the salt please"],
        listen_s=0.1,
        game_timeout_s=0.25,
    )
    await rig.start()
    try:
        from household.questions import RoomQuestions

        await rig.bridge.ensure_conn(MAYA)
        await rig.bridge.ensure_conn(ROBIN)
        key = (SAT_ID, ROOM)
        first = RoomQuestions(rig.hh_brain.questions, *key, MAYA)
        second = RoomQuestions(rig.hh_brain.questions, *key, ROBIN)
        first.command("Start the game of questions now")
        first.command("Two on separate devices")
        first.command("Why do you ask?", lambda *_: "ok")
        second.command("Why shouldn't I?", lambda *_: "ok")
        rig.bridge._turn_flags[MAYA] = (True, False)
        rig.core._arm_game_timer(rig.transport, MAYA)
        # Maya asks to stop, then stays silent: timeout pauses the game and ends active state.
        game = rig.hh_brain.questions._get(key)
        assert game is not None
        game.stop_asked = True
        await until(lambda: any("paused" in s.lower() for s in rig.tts.said), 3.0)
        assert not rig.hh_brain.questions.active(key)
        assert rig.core._game_timer_identity is None and rig.core._game_due is None
        await wait_idle(rig, 2.0)
        await rig.speak(Step("maya", "pass the salt please", wake=False, seconds=0.8))
        await wait_idle(rig, 2.0)
        assert rig.llm.user_texts == []
    finally:
        await rig.stop()


# ============================================================================
# Scene (h): open question ("Did you mean Dashiell Hammett?" / "Yes.")
# ============================================================================


def _hammett_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
    if after_tool:
        yield ("text", f"TOOL:{messages[-1].get('content', '')}")
        return
    low = user.strip().lower()
    if "hammett" in low:
        yield ("text", "Did you mean Dashiell Hammett?")
    elif "maltese falcon" in low:
        yield ("text", "Should I start at chapter one?")
    elif "office light" in low:
        yield ("text", "Should I turn the office light on?")
    elif low.startswith("yes"):
        if _assistant_saw(messages, "Should I start at chapter one?"):
            yield ("text", "Starting chapter one.")
        elif _assistant_saw(messages, "Did you mean Dashiell Hammett?"):
            yield ("text", "Playing Dashiell Hammett.")
        elif _assistant_saw(messages, "Should I turn the office light on?"):
            yield ("tool_calls", [{"id": "l1", "name": "office_light", "args": {"on": True}}])
        else:
            yield ("text", "MISSING-QUESTION")
    else:
        yield ("text", f"ECHO:{user}")


@pytest.mark.scorecard(kind="family", followup=True, person="adult")
@pytest.mark.parametrize("room_kind", ["private", "shared"])
@pytest.mark.parametrize(
    ("who", "seconds", "score", "expect_restricted"),
    [
        ("maya", 1.2, None, False),           # recognized adult
        ("maya", 0.5, 0.18, None),            # short doubtful adult (restricted in shared, adult in private)
        ("robin", 1.4, None, False),          # another enrolled adult
        pytest.param("pip", 1.4, None, True, marks=pytest.mark.scorecard(person="child")),             # enrolled child
        pytest.param("stranger", 2.8, None, True, marks=pytest.mark.scorecard(person="unknown")),        # long unknown voice
        pytest.param("stranger", 0.5, 0.0, None, marks=pytest.mark.scorecard(person="unknown")),         # short unknown voice (restricted in shared, carried in private)
    ],
)
async def test_scene_h_open_question_yes_every_speaker_and_room(
    tmp_path: Path, room_kind: str, who: str, seconds: float, score: float | None, expect_restricted: bool | None,
) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["Play a book by Hammett", "Yes."],
        llm_handler=_hammett_llm,
        addressed="on",
        decision_score=lambda _text, src: 0.95 if src == "wake" else 0.01,
        local_decision=True,
        room_kind=room_kind,
        enroll_pip=True,
        enroll_robin=True,
        listen_s=0.9,
    )

    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "Play a book by Hammett", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert rig.tts.said[0] == "Did you mean Dashiell Hammett?"
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step(who, "Yes.", wake=False, seconds=seconds, score=score))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        assert rig.tts.said[1] == "Playing Dashiell Hammett."
        assert rig.bridge.turns[-1]["turn_source"] == "followup"
        want_restricted = (room_kind == "shared") if expect_restricted is None else expect_restricted
        if want_restricted:
            assert rig.bridge.turns[-1]["limit"] == "restricted"
        else:
            assert rig.bridge.turns[-1]["limit"] is None
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="guest", followup=False, person="unknown")
@pytest.mark.parametrize("room_kind", ["private", "shared"])
async def test_scene_h_wake_word_or_expired_window_or_private_question_sees_nothing(
    tmp_path: Path, room_kind: str,
) -> None:
    # 1. Wake word before "Yes." by stranger sees nothing.
    sub1 = tmp_path / "wake"
    sub1.mkdir()
    rig = make_rig(
        sub1,
        stt_texts=["Play a book by Hammett", "Yes."],
        llm_handler=_hammett_llm,
        room_kind=room_kind,
        listen_s=0.35,
    )
    await rig.start()
    try:
        await rig.speak(Step("maya", "Play a book by Hammett", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_idle(rig, 3.0)
        await rig.speak(Step("stranger", "Yes.", wake=True, seconds=2.8))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        assert "MISSING-QUESTION" in rig.tts.said[1]
        assert rig.bridge.turns[-1]["turn_source"] == "wake"
    finally:
        await rig.stop()

    # 2. Button press after the listening window expired sees nothing.
    sub2 = tmp_path / "button"
    sub2.mkdir()
    rig2 = make_rig(
        sub2,
        stt_texts=["Play a book by Hammett", "Yes."],
        llm_handler=_hammett_llm,
        room_kind=room_kind,
        listen_s=0.35,
    )
    await rig2.start()
    try:
        await rig2.speak(Step("maya", "Play a book by Hammett", wake=True, seconds=1.5))
        await until(lambda: len(rig2.tts.said) == 1, 4.0)
        await wait_idle(rig2, 3.0)
        await rig2.speak(Step("stranger", "Yes.", wake=None, seconds=2.8))
        await until(lambda: len(rig2.tts.said) == 2, 4.0)
        assert "MISSING-QUESTION" in rig2.tts.said[1]
        assert rig2.bridge.turns[-1]["turn_source"] is None
    finally:
        await rig2.stop()

    # 3. Question with private record in Maya's memory sees nothing even in follow-up.
    sub3 = tmp_path / "private"
    sub3.mkdir()
    rig3 = make_rig(
        sub3,
        stt_texts=["Play a book by Hammett", "Yes."],
        llm_handler=_hammett_llm,
        room_kind=room_kind,
        adult_caps="all",
        listen_s=0.9,
    )
    from household.memory_view import Event

    assert rig3.hh_brain._memory_policy is not None
    rig3.hh_brain._memory_policy.append(Event(
        session_id="old", said_by="Maya", kind="remember", text="Private vault code is HAMMETT-77", visibility="person",
    ))
    rig3.hh_brain._memory_policy.flush()
    await rig3.start()
    try:
        runs_before = rig3.dev.runs
        await rig3.speak(Step("maya", "Play a book by Hammett", wake=True, seconds=1.5))
        await until(lambda: len(rig3.tts.said) == 1, 4.0)
        await wait_listening(rig3, after_runs=runs_before)
        await rig3.speak(Step("stranger", "Yes.", wake=False, seconds=2.8))
        await until(lambda: len(rig3.tts.said) == 2, 4.0)
        assert "MISSING-QUESTION" in rig3.tts.said[1]
    finally:
        await rig3.stop()


@pytest.mark.scorecard(kind="guest", followup=False, person="unknown")
async def test_scene_h_truncated_long_reply_and_barge_in_never_hand_over_unspoken_question(tmp_path: Path) -> None:
    # 1. Long reply (>40 words) cut with "Want me to go on?" — its unsaid tail ends in a question.
    unsaid_q = "Should I buy the red jacket?"
    long_reply = " ".join(f"word{i}" for i in range(1, 65)) + f". {unsaid_q}"

    def long_llm(user: str, messages: list[dict[str, Any]], after_tool: bool) -> Any:
        del after_tool
        low = user.strip().lower()
        if "jacket" in low:
            yield ("text", long_reply)
        elif low.startswith("yes"):
            yield ("text", "BOUGHT-RED" if unsaid_q in str(messages[0].get("content", "")) else "MISSING-QUESTION")
        else:
            yield ("text", f"ECHO:{user}")

    sub1 = tmp_path / "trunc"
    sub1.mkdir()
    rig1 = make_rig(
        sub1,
        stt_texts=["Tell me about the jacket", "Yes, please."],
        llm_handler=long_llm,
        room_kind="shared",
        listen_s=0.9,
    )
    await rig1.start()
    try:
        runs_before = rig1.dev.runs
        await rig1.speak(Step("maya", "Tell me about the jacket", wake=True, seconds=1.5))
        await until(lambda: len(rig1.tts.said) == 1, 4.0)
        assert "Want me to go on?" in rig1.tts.said[0]
        assert unsaid_q not in rig1.tts.said[0]
        await wait_listening(rig1, after_runs=runs_before)

        # Stranger answers in follow-up: satellite did NOT speak unsaid_q, so spoken_question is None.
        await rig1.speak(Step("stranger", "Yes, please.", wake=False, seconds=2.8))
        await until(lambda: len(rig1.tts.said) == 2, 4.0)
        assert "MISSING-QUESTION" in rig1.tts.said[1]
        assert rig1.bridge.turns[-1]["spoken_question"] is None
    finally:
        await rig1.stop()

    # 2. Barge-in before the end of a spoken question: satellite sends no spoken_question.
    sub2 = tmp_path / "barge"
    sub2.mkdir()
    rig2 = make_rig(
        sub2,
        stt_texts=["Play a book by Hammett", "Yes, play that one."],
        llm_handler=_hammett_llm,
        room_kind="shared",
        barge_in=True,
        listen_s=0.9,
    )
    rig2.tts = Tts(seconds=1.5)
    rig2.core._tts = rig2.tts
    rig2.dev.speed = 2.0
    await rig2.start()
    try:
        await rig2.speak(Step("maya", "Play a book by Hammett", wake=True, seconds=1.5))
        await until(lambda: rig2.transport.phase is Phase.SPEAKING, 4.0)
        await asyncio.sleep(0.1)
        await rig2.core.interrupt()
        await until(lambda: rig2.transport.phase is Phase.LISTENING, 4.0)
        await rig2.speak(Step("stranger", "Yes, play that one.", wake=False, seconds=2.8))
        await until(lambda: len(rig2.bridge.turns) >= 2, 4.0)
        assert rig2.bridge.turns[-1]["spoken_question"] is None
        assert "MISSING-QUESTION" in rig2.bridge.turns[-1]["reply"]
    finally:
        await rig2.stop()


@pytest.mark.scorecard(kind="guest", followup=True, person="unknown")
async def test_scene_h_lowered_answer_keeps_lowered_rights_and_two_questions_in_a_row(tmp_path: Path) -> None:
    rig = make_rig(
        tmp_path,
        stt_texts=["Turn on the office light", "Yes.", "Play a book by Hammett", "Play The Maltese Falcon", "Yes."],
        llm_handler=_hammett_llm,
        room_kind="shared",
        enroll_pip=True,
        listen_s=0.9,
    )
    await rig.start()
    try:
        # 1. Stranger answers Maya's office-light question in follow-up: sees question, but office_light is refused.
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "Turn on the office light", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step("stranger", "Yes.", wake=False, seconds=2.8))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        assert "not allowed" in rig.tts.said[1].lower()
        assert rig.hh_brain._ha.calls == []
        await wait_idle(rig, 3.0)

        # 2. Two questions in a row: stranger sees only the second question, never the first.
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "Play a book by Hammett", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 3, 4.0)
        await wait_listening(rig, after_runs=runs_before)

        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "Play The Maltese Falcon", wake=False, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 4, 4.0)
        assert rig.tts.said[3] == "Should I start at chapter one?"
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step("stranger", "Yes.", wake=False, seconds=2.8))
        await until(lambda: len(rig.tts.said) == 5, 4.0)
        assert rig.tts.said[4] == "Starting chapter one."
        assert "Dashiell Hammett" not in rig.llm.calls[-1][0]["content"]
    finally:
        await rig.stop()


@pytest.mark.scorecard(kind="adult", followup=True, person="maya")
async def test_scene_i_meet_brand_new_person_change_kind_and_forget(tmp_path: Path) -> None:
    """Maya introduces a brand-new name ('robin') with NO newcomers entry, confirms, hears the
    default-kind announcement once, changes Robin to a child within 30s, then forgets Robin."""
    speech = "I went for a long walk in the park today and cooked a nice dinner with fresh herbs and bread."
    rig = make_rig(
        tmp_path,
        stt_texts=[
            "meet robin",
            "yes, you can learn my voice",
            speech,
            speech,
            speech,
            "yes, that was robin",
            "change that to a child",
            "forget robin",
            "yes, delete robin's voice",
        ],
        newcomers=None,
        room_kind="shared",
        listen_s=0.9,
    )
    await rig.start()
    try:
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "meet robin", wake=True, seconds=1.5))
        await until(lambda: len(rig.tts.said) == 1, 4.0)
        assert "Hi Robin" in rig.tts.said[0]
        await wait_listening(rig, after_runs=runs_before)

        runs_before = rig.dev.runs
        await rig.speak(Step("robin", "yes, you can learn my voice", wake=False, seconds=2.0))
        await until(lambda: len(rig.tts.said) == 2, 4.0)
        await wait_listening(rig, after_runs=runs_before)

        for turn_i in range(3):
            runs_before = rig.dev.runs
            await rig.speak(Step("robin", speech, wake=False, seconds=11.0))
            await until(lambda n=3 + turn_i: len(rig.tts.said) >= n, 6.0)
            if "about to remember" in rig.tts.said[-1]:
                break
            await wait_listening(rig, after_runs=runs_before)
        assert "about to remember" in rig.tts.said[-1]
        await wait_listening(rig, after_runs=runs_before)

        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "yes, that was robin", wake=False, seconds=2.0))
        await until(lambda: any("treating Robin as an adult" in s for s in rig.tts.said), 4.0)
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT
        await wait_listening(rig, after_runs=runs_before)

        # Within the 30s window, Maya changes Robin to a child.
        await rig.speak(Step("maya", "change that to a child", wake=False, seconds=2.0))
        await until(lambda: any("treating Robin as a child now" in s for s in rig.tts.said), 4.0)
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD
        await wait_idle(rig, 3.0)

        # Forget Robin removes all of Robin from the voice file.
        runs_before = rig.dev.runs
        await rig.speak(Step("maya", "forget robin", wake=True, seconds=1.5))
        await until(lambda: any("deletes what I learned" in s for s in rig.tts.said), 4.0)
        await wait_listening(rig, after_runs=runs_before)

        await rig.speak(Step("maya", "yes, delete robin's voice", wake=False, seconds=2.0))
        await until(lambda: any("no longer know Robin" in s for s in rig.tts.said), 4.0)
        store = ProfileStore.load(rig.profiles)
        assert "robin" not in store.roles and "robin" not in store.introduced
    finally:
        await rig.stop()
