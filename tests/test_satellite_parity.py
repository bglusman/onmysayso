"""Executable satellite parity matrix across every voice and chat surface.

Every ``"yes"`` cell in ``PARITY`` MUST have a proof function in ``PROOFS`` that runs against that satellite's real
wiring with fake mic/recognizer/core (no network, no loopback sockets). Every other cell is either ``"gap: <what is
missing>"`` or a concrete physical impossibility reason.

A ratchet checks ``VoiceCore.__init__`` parameters and ``CoreBrain`` shared hooks so new shared features cannot be
added without being accounted for in this table.

Made-up names only: rina, kael, maya, theo.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import os
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from esphome_satellite.config import parse_config as parse_esphome
from esphome_satellite.session import Session as EspSession
from livekit_agent.config import parse_config as parse_lk
from livekit_agent.matrix_client import MatrixClient
from livekit_agent.matrix_config import parse_matrix
from livekit_agent.matrix_main import recording_line
from livekit_agent.matrix_text import TextChats
from livekit_agent.matrix_watcher import LEGACY_CALL_NOTICE, Watcher
from livekit_agent.room_agent import check_recording
from local_satellite.config import parse_config as parse_local
from local_satellite.session import Session as LocalSession
from onmysayso_client.core_brain import SPOKEN_ERRORS, CoreBrain
from onmysayso_client.hearing import CallAccountPicker
from onmysayso_client.people import People
from onmysayso_voice import hosted_tts
from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.speakerid.introduce import Introductions
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier, VoiceChannel
from onmysayso_voice.transport import Speaker, TranscriptWakeDetector, VoiceCore, WakeGate
from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber
from onmysayso_voice.transport.raw_audio import check_recording_dir
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.transport.wake_gate import WakeMatch
from onmysayso_voice.wake import match_wake, wake_exact
from web_client import server as web_server
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.tts import Synthesize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core-py"))

from household.brain import build_household_config
from household.config import parse_config as parse_household

SATELLITES = ("esphome", "local", "matrix_call", "matrix_chat", "web")

# ---------------------------------------------------------------------------------------------------------------
# Parity matrix DATA: every cell is "yes" (proved below), "gap: <what is missing>", or a physical reason.
# ---------------------------------------------------------------------------------------------------------------

PARITY: dict[str, dict[str, str]] = {
    "introductions": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "gap: the core does not tell voices apart for a web page; a spoken turn gets what its device entry gives typing",
    },
    "voice_recognition": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "gap: the core does not tell voices apart for a web page; a spoken turn gets what its device entry gives typing",
    },
    "unknown_speaker": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "yes",
        "web": "yes",
    },
    "who_am_i": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "yes",
        "web": "not proven: the web page has not been tried with this against the real core",
    },
    "learning_more": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "gap: the core does not tell voices apart for a web page; a spoken turn gets what its device entry gives typing",
    },
    "unprepared_newcomer": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "gap: the core does not tell voices apart for a web page; a spoken turn gets what its device entry gives typing",
    },
    "confirmation": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "yes",
        "web": "not proven: the web page has not been tried with this against the real core",
    },
    "multi_person_games": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "gap: TextChats does not wire game_timeout countdowns",
        "web": "not proven: the web page has not been tried with this against the real core",
    },
    "timers_alarms_reminders": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "yes",
        "web": "yes",
    },
    "announcements_send": {
        "esphome": "not proven: stub brain only checks forwarding",
        "local": "not proven: stub brain only checks forwarding",
        "matrix_call": "not proven: stub brain only checks forwarding",
        "matrix_chat": "not proven: stub brain only checks forwarding",
        "web": "not proven: the web page has not been tried with this against the real core",
    },
    "announcements_receive": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "gap: TextChats does not wire set_household_notify_sink",
        "web": "not proven: the web page has not been tried with this against the real core",
    },
    "announcements_wait_for_commands": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "gap: only the beep of the page waits, while the talk button is held (apps/web-client/tests/test_js.py); no setting",
    },
    "person_presence_routing": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "gap: calls are not registered as person locations for tell <person> or household-only call broadcast (Part D.9)",
        "matrix_chat": "gap: chats are not registered as person locations for tell <person> (Part D.9)",
        "web": "not proven: the web page has not been tried with this against the real core",
    },
    "what_can_you_do": {
        "esphome": "not proven: stub brain only checks forwarding",
        "local": "not proven: stub brain only checks forwarding",
        "matrix_call": "not proven: stub brain only checks forwarding",
        "matrix_chat": "not proven: stub brain only checks forwarding",
        "web": "not proven: the web page has not been tried with this against the real core",
    },
    "privacy_phrases": {
        "esphome": "not proven: stub brain only checks forwarding",
        "local": "not proven: stub brain only checks forwarding",
        "matrix_call": "not proven: stub brain only checks forwarding",
        "matrix_chat": "not proven: stub brain only checks forwarding",
        "web": "yes",
    },
    "barge_in": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "hold-to-talk: no continuous stream to barge into",
    },
    "followup_listening": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "yes",
        "web": "hold-to-talk: button press per turn",
    },
    "solo_call_addressing": {
        "esphome": "shared room mic: cannot count people in the room",
        "local": "shared room mic: cannot count people in the room",
        "matrix_call": "removed: explicit wake_word setting wins and the addressed check is never skipped",
        "matrix_chat": "yes",
        "web": "hold-to-talk: button already means addressed",
    },
    "talk_button": {  # start listening with no wake word; press again or silence ends it
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "gap: a call has no button or talk key",
        "matrix_chat": "typed: there is no voice",
        "web": "hold-to-talk: the button is the only way to speak",
    },
    "wake_phrase_joined_words": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "hold-to-talk: no wake word",
    },
    "wake_word_stripped_in_always": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "hold-to-talk: no wake word",
    },
    "wake_word_by_voice": {
        "esphome": "yes",
        "local": "gap: local-satellite creates WakeGate with switchable=False",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "hold-to-talk: no wake word",
    },
    "debug_recording": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "gap: the core keeps no audio of a web page's turns",
    },
    "spoken_errors": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "yes",
        "web": "gap: errors are shown on the page, not spoken",
    },
    "talking_on": {  # what was said last counts: nothing waits behind an answer nobody waits for any more
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: each message gets its own answer",
        "web": "hold-to-talk: the button cancels the answer before",
    },
    "books_on_this_device": {  # audiobooks, and ebooks read aloud
        "esphome": "yes (needs non-loopback [core] url or [core] stream_url)",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: nobody listens",
        "web": "gap: the page has a player for it that no test has run in a browser",
    },
    "music_on_this_device": {
        "esphome": "gap: Music Assistant gives its sound only to players registered with it; the core asks for none",
        "local": "gap: Music Assistant gives its sound only to players registered with it; the core asks for none",
        "matrix_call": "gap: Music Assistant gives its sound only to players registered with it; the core asks for none",
        "matrix_chat": "typed: nobody listens",
        "web": "gap: Music Assistant gives its sound only to players registered with it; the core asks for none",
    },
    "legacy_call_invite_reply": {
        "esphome": "not a Matrix client",
        "local": "not a Matrix client",
        "matrix_call": "yes",
        "matrix_chat": "same Matrix room watcher as matrix_call",
        "web": "not a Matrix client",
    },
    "version_handshake": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "yes",
        "web": "gap: the page sends no version of its own (the core serves it)",
    },
    "hosted_voice": {
        "esphome": "yes",
        "local": "yes",
        "matrix_call": "yes",
        "matrix_chat": "typed: there is no voice",
        "web": "mock server: the page plays no synthesized speech",
    },
}

# Every VoiceCore.__init__ parameter and CoreBrain hook accounted for in PARITY (ratchet for new shared features).
KNOWN_VOICE_CORE_PARAMS: dict[str, str] = {
    "transcriber": "core plumbing",
    "synthesizer": "core plumbing",
    "brain": "core plumbing",
    "policy": "barge_in",
    "voice_id": "voice_recognition",
    "person_picker": "voice_recognition",
    "turn_checker": "voice_recognition",
    "keep_history": "core plumbing",
    "vad_factory": "core plumbing",
    "segmenter_factory": "core plumbing",
    "guard_s": "barge_in",
    "drain_timeout_s": "core plumbing",
    "raw_audio_dir": "debug_recording",
    "raw_audio_account": "debug_recording",
    "game_timeout_s": "multi_person_games",
    "wake_gate": "followup_listening",
    "reply_target_words": "core plumbing",
    "reply_absolute_words": "core plumbing",
    "reply_detail_words": "core plumbing",
    "rest_min_score": "confirmation",
    "stream_first_sentence": "core plumbing",
    "unfinished_wait_s": "core plumbing",
    "announce_wait_s": "announcements_wait_for_commands",
    "barge_words": "barge_in",
    "barge_verify_ms": "barge_in",
    "voice_gate": "barge_in",
    "barge_voice_ms": "barge_in",
    "barge_pause": "barge_in",
    "open_room": "talking_on",
    "stale_turn_s": "talking_on",
    "wait_sign_s": "talking_on",
    "on_event": "core plumbing",
    "clock": "core plumbing",
    "sleep": "core plumbing",
}

KNOWN_CORE_BRAIN_HOOKS: dict[str, str] = {
    "accepts_check": "voice_recognition",
    "accepts_voice_context": "wake_word_by_voice",
    "accepts_known_by": "who_am_i",
    "accepts_others_listening": "core plumbing",
    "accepts_company": "core plumbing",
    "accepts_turn_source": "followup_listening",
    "accepts_spoken_question": "confirmation",
    "accepts_stream": "core plumbing",
    "accepts_interim": "core plumbing",
    "accepts_voice_permit": "hosted_voice",
    "set_notify_sink": "timers_alarms_reminders",
    "set_household_notify_sink": "announcements_receive",
    "set_stream_duck": "books_on_this_device",
    "set_stream_sink": "books_on_this_device",
    "set_stream_url_handlers": "books_on_this_device",
    "take_verbatim": "multi_person_games",
    "take_ignored": "followup_listening",
    "take_listening_mode": "wake_word_by_voice",
    "set_introduced_role_source": "introductions",
}

# ---------------------------------------------------------------------------------------------------------------
# Shared synthetic voices & fakes (no network, no loopback sockets, made-up names only)
# ---------------------------------------------------------------------------------------------------------------

RINA_ID, KAEL_ID, MAYA_ID, THEO_ID = "@rina:example.test", "@kael:example.test", "@maya:example.test", "@theo:example.test"
BOT_ID, BOT_DEV, ROOM_ID = "@bot:example.test", "BOTDEV", "!family:example.test"
RINA_ACCT, KAEL_ACCT, MAYA_ACCT, SOMEONE_ACCT = "acct-rina", "acct-kael", "acct-maya", "acct-someone"
VOICES = {"rina": 1, "kael": 2, "maya": 3, "theo": 4, "stranger": 5}
YES_LINE = "Yes, you can learn my voice."


def _sound(level: float, seconds: float = 8.0) -> bytes:
    return np.full(int(seconds * SAMPLE_RATE), int(level * 3000), "<i2").tobytes()


def _speech(level: float = 1.0, ms: int = 700) -> bytes:
    return bytes(16 * ms * 2) + _sound(level, ms / 1000) + bytes(16 * 900 * 2)


def _embed(x: np.ndarray) -> np.ndarray:
    active = x[np.abs(x) > 0.01]
    level = float(np.mean(active if len(active) else x)) * 32768 / 3000
    low = max(0, min(6, int(level + 1e-3)))
    v = np.zeros(8)
    frac = max(0.0, min(1.0, level - low))
    v[low], v[low + 1] = 1 - frac, frac
    return v


class RecordingTts(StubSynthesizer):
    def __init__(self) -> None:
        super().__init__()
        self.spoken: list[str] = []

    async def synthesize_pcm(self, text: str):
        self.spoken.append(text)
        async for chunk in super().synthesize_pcm(text):
            yield chunk


def _make_profiles(tmp_path: Path, *, include_maya: bool = False, channel: VoiceChannel = VoiceChannel.HOUSE) -> Path:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("rina", Role.ADULT, [_embed(np.frombuffer(_sound(VOICES["rina"]), "<i2") / 32768)], channel=channel)
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(VOICES["kael"]), "<i2") / 32768)], channel=channel)
    if include_maya:
        store.enroll("maya", Role.CHILD, [_embed(np.frombuffer(_sound(VOICES["maya"]), "<i2") / 32768)], channel=channel)
    store.save(path)
    return path


class RecordingBrain:
    """Fake CoreBrain implementing the exact hook surface of ``onmysayso_client.core_brain.CoreBrain``."""

    accepts_check = True
    accepts_voice_context = True
    accepts_known_by = True
    accepts_turn_source = True
    accepts_spoken_question = True
    accepts_stream = False
    accepts_interim = False

    def __init__(self, reply_text: str = "Okay.") -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, Any]] = []
        self.notify_sink: Any = None
        self.household_sink: Any = None
        self.notify_states: list[tuple[str, str, str]] = []
        self.mode_requests: list[str] = []
        self.verbatim_next = False
        self.ignored_next = False
        self.flags = (False, False)
        self.closed = False
        self.timeouts: list[str] = []

    def set_notify_sink(self, sink: Any) -> None:
        self.notify_sink = sink

    def set_household_notify_sink(self, sink: Any) -> None:
        self.household_sink = sink

    def notify_state(self, account: str, notify_id: str, state: str) -> None:
        self.notify_states.append((account, notify_id, state))

    def take_verbatim(self, identity: str) -> bool:
        out, self.verbatim_next = self.verbatim_next, False
        return out

    def take_ignored(self, identity: str) -> bool:
        out, self.ignored_next = self.ignored_next, False
        return out

    def take_listening_mode(self, identity: str) -> str | None:
        return self.mode_requests.pop(0) if self.mode_requests else None

    def turn_flags(self, identity: str) -> tuple[bool, bool]:
        return self.flags

    def plays_here(self) -> bool:
        return False

    async def game_timeout(self, identity: str) -> str:
        self.timeouts.append(identity)
        return "Time is up!" if self.flags[0] else ""

    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess, **kw: Any) -> str:
        self.calls.append({"text": text, "access": access, "kw": kw})
        return self.reply_text

    async def close(self) -> None:
        self.closed = True


class RosterTransport(FakeTransport):
    """FakeTransport with a controllable room roster for multi-participant call proofs."""

    def __init__(self, roster: list[Speaker | None] | None, play_seconds: float = 0.0) -> None:
        super().__init__(play_seconds)
        self._roster = roster

    async def roster(self) -> list[Speaker | None] | None:
        return self._roster


async def _wait_until(pred: Callable[[], bool], timeout_s: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not pred():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.005)


class _TurnWaiter:
    """Tracks ``VoiceCore`` turn completions via ``on_event`` so tests wait for the condition instead of sleeping."""

    def __init__(self, core: VoiceCore) -> None:
        self.done = 0
        self._event = asyncio.Event()
        prev = core._on_event

        def hook(name: str, detail: str) -> None:
            if name == "turn" and detail != "start":
                self.done += 1
                self._event.set()
            if prev is not None:
                prev(name, detail)

        core._on_event = hook

    async def wait_done(self, target: int, timeout_s: float = 5.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout_s
        while self.done < target:
            self._event.clear()
            if self.done >= target:
                break
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise AssertionError(f"timed out waiting for turn {target} (got {self.done})")
            await asyncio.wait_for(self._event.wait(), remaining)
        # Let VoiceCore._work finish clearing state.active_task after ("turn", outcome) fires in _turn's finally block.
        for _ in range(6):
            await asyncio.sleep(0)


async def _drive_core(core: VoiceCore, t: FakeTransport, script: Callable[[], Any]) -> None:
    task = asyncio.create_task(core.run(t))
    try:
        await script()
    finally:
        t.close()
        await asyncio.wait_for(task, 5)


class _DummyVad:
    def is_speech(self, frame: bytes) -> bool:
        return max(abs(x) for x in np.frombuffer(frame[: len(frame) // 2 * 2], "<i2")) > 500 if frame else False


class _DummyRoom:
    def devices(self) -> list[Any]:
        return []


def _people_dict(profiles: Path, *, newcomers: dict[str, str] | None = None, children: list[str] | None = None,
                 still_learning: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "profiles": str(profiles),
        "unknown": SOMEONE_ACCT,
        "accounts": {"rina": RINA_ACCT, "kael": KAEL_ACCT},
        "still_learning": still_learning,
    }
    if newcomers is not None:
        out["newcomers"] = newcomers
    if children is not None:
        out["children"] = children
    return out


def _esp_session(tmp_path: Path, brain: RecordingBrain, *, people: dict[str, Any] | None = None,
                 env: dict[str, str] | None = None, barge_in: bool = False,
                 wake_phrases: list[str] | None = None,
                 hosted: dict[str, str] | None = None, local_voice: bool = True) -> EspSession:
    listening: dict[str, Any] = {"barge_in": barge_in, "barge_in_min_words": 0}
    if wake_phrases is not None:
        listening["phrases"] = wake_phrases
    raw: dict[str, Any] = {
        "device": {"host": "127.0.0.1", "wake_word": "okay_nabu"},
        "room": {"name": "kitchen", "kind": "private", "account": RINA_ACCT},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "kitchen-voice", "token_env": "ESP_TOKEN"},
        "stt": {"host": "127.0.0.1", "port": 1},
        "tts": {"host": "127.0.0.1", "port": 2},
        "listening": listening,
    }
    if people is not None:
        raw["people"] = people
    if env and "ONMYSAYSO_RAW_AUDIO_DIR" in env:
        raw["recording"] = {"consent": True}
    return EspSession(
        parse_esphome({k: v for k, v in raw.items() if local_voice or k != "tts"} | ({} if hosted is None else {"hosted_voice": hosted})),
        environ={"ESP_TOKEN": "tok", **(env or {})},
        stt=StubTranscriber(),
        tts=RecordingTts() if local_voice else None,
        brain=brain,
        vad_factory=_DummyVad,
        stand_in=object(),
    )


def _local_session(tmp_path: Path, brain: RecordingBrain, *, people: dict[str, Any] | None = None,
                   env: dict[str, str] | None = None, wake: str = "acoustic", echo: str = "mute",
                   wake_phrases: list[str] | None = None,
                 hosted: dict[str, str] | None = None, local_voice: bool = True) -> LocalSession:
    listening: dict[str, Any] = {"wake": wake}
    if wake_phrases is not None:
        listening["phrases"] = wake_phrases
    raw: dict[str, Any] = {
        "device": {"input": "Desk Mic", "output": "Desk Speaker"},
        "room": {"name": "office", "kind": "private", "account": RINA_ACCT},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "office-sat", "token_env": "SAT_TOKEN"},
        "stt": {"host": "127.0.0.1", "port": 1},
        "tts": {"host": "127.0.0.1", "port": 2},
        "listening": listening,
        "echo": {"mode": echo, "barge_in_min_words": 0, "guard_ms": 0},
    }
    if people is not None:
        raw["people"] = people
    if env and "ONMYSAYSO_RAW_AUDIO_DIR" in env:
        raw["recording"] = {"consent": True}
    return LocalSession(
        parse_local({k: v for k, v in raw.items() if local_voice or k != "tts"} | ({} if hosted is None else {"hosted_voice": hosted})),
        _DummyRoom(),  # type: ignore[arg-type]
        environ={"SAT_TOKEN": "tok", **(env or {})},
        spotter=object(),  # type: ignore[arg-type]
        stt=StubTranscriber(),
        tts=RecordingTts() if local_voice else None,
        brain=brain,
        vad_factory=_DummyVad,
    )


def _lk_cfg(*, people: dict[str, Any] | None = None, wake_word: str = "required",
            wake_phrases: list[str] | None = None, hosted: dict[str, str] | None = None, local_voice: bool = True) -> Any:
    raw: dict[str, Any] = {
        "livekit": {"url": "ws://192.0.2.10:7880"},
        "rooms": {"names": [ROOM_ID]},
        "e2ee": {"default": False, "plaintext_rooms": [ROOM_ID]},
        "stt": {"host": "192.0.2.20", "port": 10300},
        "tts": {"host": "192.0.2.20", "port": 10210},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "matrix-call", "token_env": "CORE_TOKEN"},
        "agent": {
            "engine": "core",
            "brain": "core",
            "barge_in": True,
            "barge_in_min_words": 0,
            "wake_word": wake_word,
        },
        "participants": {"adults": [RINA_ID, KAEL_ID], "children": [MAYA_ID]},
    }
    if wake_phrases is not None:
        raw["agent"]["wake_phrases"] = wake_phrases
    if people is not None:
        raw["people"] = people
    if hosted is not None:
        raw["hosted_voice"] = hosted
    if not local_voice:
        del raw["tts"]
    return parse_lk(raw, {"CORE_TOKEN": "tok"})


def _matrix_core(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, brain: RecordingBrain, *,
                 people: dict[str, Any] | None = None, wake_word: str = "required",
                 wake_phrases: list[str] | None = None,
                 env: dict[str, str] | None = None) -> VoiceCore:
    from livekit_agent import room_agent

    monkeypatch.setattr(room_agent, "CoreBrain", lambda *a, **k: brain)
    monkeypatch.setattr(room_agent, "WyomingSTT", lambda *a, **k: StubTranscriber())
    monkeypatch.setattr(room_agent, "WyomingTTS", lambda *a, **k: StubSynthesizer())
    monkeypatch.setattr(room_agent, "voice_gate_for", lambda _cfg: None)
    cfg = _lk_cfg(people=people, wake_word=wake_word, wake_phrases=wake_phrases)
    return room_agent.build_core(cfg, environ={"CORE_TOKEN": "tok", **(env or {})}, room=ROOM_ID)


def _wire_for_satellite(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str, brain: RecordingBrain, *,
                        people: dict[str, Any] | None = None, wake_word: str = "required",
                        wake_phrases: list[str] | None = None, env: dict[str, str] | None = None,
                        barge_in: bool = False) -> VoiceCore:
    if sat == "esphome":
        core = _esp_session(tmp_path, brain, people=people, env=env, barge_in=barge_in, wake_phrases=wake_phrases).core
        if wake_word == "off":
            core._gate.set_mode("always")
        return core
    if sat == "local":
        wake = "off" if wake_word == "off" else "acoustic"
        echo = "software" if barge_in else "mute"
        return _local_session(tmp_path, brain, people=people, env=env, wake=wake, echo=echo, wake_phrases=wake_phrases).core
    if sat == "matrix_call":
        return _matrix_core(monkeypatch, tmp_path, brain, people=people, wake_word=wake_word,
                            wake_phrases=wake_phrases, env=env)
    raise AssertionError(f"unexpected voice satellite: {sat}")


def _register_house_speakers(t: FakeTransport, sat: str, people: dict[str, Any] | None) -> Speaker:
    if sat == "matrix_call":
        sp = Speaker(RINA_ID, Tier.ADULT)
        t.add_speaker(sp)
        return sp
    sp = Speaker(RINA_ACCT, Tier.ADULT)
    if people is not None:
        accounts = [people["unknown"], *people["accounts"].values(), *people.get("newcomers", {}).values()]
        for acct in dict.fromkeys((RINA_ACCT, *accounts)):
            tier = Tier.RESTRICTED if acct == people["unknown"] or acct in [
                {**people["accounts"], **people.get("newcomers", {})}.get(c) for c in people.get("children", ())
            ] else Tier.ADULT
            t.add_speaker(Speaker(acct, tier))
    else:
        t.add_speaker(sp)
    return sp


class _FakeMatrixClient:
    def __init__(self, others: tuple[str, ...] = ()) -> None:
        self.posted: list[tuple[str, str, bool]] = []
        self.others = list(others)
        self.asking = RINA_ID

    async def room_state(self, room_id: str) -> list[dict[str, Any]]:
        def m(u: str) -> dict[str, Any]:
            return {"type": "m.room.member", "state_key": u, "content": {"membership": "join"}}
        return [m(BOT_ID), m(self.asking), *map(m, self.others)]

    async def send_notice(self, room_id: str, text: str, *, notify: bool = False) -> None:
        self.posted.append((room_id, text, notify))


async def _chat_turn(text: str, *, sender: str = RINA_ID, others: tuple[str, ...] = (),
                     brain: RecordingBrain | None = None,
                     after: Callable[[_FakeMatrixClient, RecordingBrain], None] | None = None) -> tuple[_FakeMatrixClient, RecordingBrain]:
    client = _FakeMatrixClient(others)
    client.asking = sender
    b = brain or RecordingBrain("re: " + text)
    directory = ParticipantDirectory({RINA_ID: ("rina", Role.ADULT), KAEL_ID: ("kael", Role.ADULT), MAYA_ID: ("maya", Role.CHILD)})
    chats = TextChats(client, BOT_ID, directory, lambda _room: b)  # type: ignore[arg-type]
    ev = {
        "type": "m.room.message", "sender": sender, "event_id": "$e1",
        "origin_server_ts": int((time.time() + 1) * 1000),
        "content": {"msgtype": "m.text", "body": text},
    }
    chats.heard(ROOM_ID, [ev])
    while chats._tasks:
        await asyncio.gather(*list(chats._tasks))
    if after is not None:
        after(client, b)
        while chats._tasks:
            await asyncio.gather(*list(chats._tasks))
    await chats.close()
    return client, b


# ---------------------------------------------------------------------------------------------------------------
# Executable proofs for every "yes" cell in PARITY
# ---------------------------------------------------------------------------------------------------------------


def _prove_voice_intro(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    from onmysayso_client import people as people_mod

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path, channel=VoiceChannel.CALL if sat == "matrix_call" else VoiceChannel.HOUSE)
    brain = RecordingBrain("from core")
    pdict = _people_dict(profiles, newcomers={"maya": MAYA_ACCT}, children=["maya"])
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, people=pdict, wake_word="off")
    assert isinstance(core._brain, Introductions)
    speaker = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)

    async def run() -> None:
        t = RosterTransport([speaker])
        stt = StubTranscriber("Meet Maya.", "Yes, you can learn Maya's voice.", "I played tag today!", "My favorite animal is a dog!",
                              "I read a story!", "I like apples!")
        core._stt = stt  # type: ignore[assignment]
        await _drive_core(core, t, lambda: _converse(t, _register_house_speakers(t, sat, pdict), [
            VOICES["rina"], VOICES["rina"], VOICES["maya"], VOICES["maya"], VOICES["maya"], VOICES["maya"]
        ]))

    async def _converse(t: FakeTransport, sp: Speaker, levels: list[float]) -> None:
        waiter = _TurnWaiter(core)
        for lvl in levels:
            n = waiter.done
            t.feed(sp.identity, _speech(lvl, ms=8000))
            await waiter.wait_done(n + 1)

    asyncio.run(run())
    assert brain.calls == []  # introduction stayed local to Introductions
    loaded = ProfileStore.load(profiles)
    assert "maya" in loaded.roles and loaded.roles["maya"] is Role.CHILD
    want_ch = VoiceChannel.CALL if sat == "matrix_call" else VoiceChannel.HOUSE
    assert any(p[2] is want_ch for p in loaded._prints["maya"])


def _prove_voice_recognition(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    from onmysayso_client import people as people_mod

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path, include_maya=True)
    brain = RecordingBrain("ok")
    pdict = _people_dict(profiles, newcomers={"theo": "acct-theo"})
    pdict["accounts"]["maya"] = MAYA_ACCT
    pdict["children"] = ["maya"]
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, people=pdict, wake_word="off")
    speaker = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("hello", "hello child")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([speaker])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            sp = _register_house_speakers(t, sat, pdict)
            t.feed(sp.identity, _speech(VOICES["kael"], ms=1500))
            await waiter.wait_done(1)
            t.feed(sp.identity, _speech(VOICES["maya"], ms=1500))
            await waiter.wait_done(2)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert [(c["access"].person, c["access"].profile) for c in brain.calls] == [
        (KAEL_ACCT, "adult"),
        (MAYA_ACCT, "unknown"),
    ]


def _prove_unknown_speaker_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    from onmysayso_client import people as people_mod

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path)
    brain = RecordingBrain("ok")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, people=_people_dict(profiles), wake_word="off")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("hi")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            sp_in = _register_house_speakers(t, sat, _people_dict(profiles))
            t.feed(sp_in.identity, _speech(VOICES["stranger"], ms=1500))
            await waiter.wait_done(1)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert len(brain.calls) == 1
    if sat == "matrix_call":
        # Call fallback: keeps caller's account default, never widened beyond it.
        assert brain.calls[0]["access"].person == RINA_ID
    else:
        assert brain.calls[0]["access"].person == SOMEONE_ACCT
        assert brain.calls[0]["access"].profile == "unknown"


def _prove_who_am_i_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    from onmysayso_client import people as people_mod

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path)
    brain = RecordingBrain("You are Rina.")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, people=_people_dict(profiles), wake_word="off")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("who am I")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(VOICES["rina"], ms=1500))
            await waiter.wait_done(1)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert brain.calls[0]["kw"].get("known_by") is not None
    assert brain.calls[0]["kw"]["known_by"].how == "voice"


def _prove_learning_more_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    from onmysayso_client import people as people_mod

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path)
    brain = RecordingBrain("ok")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, people=_people_dict(profiles, still_learning=True), wake_word="off")
    assert isinstance(core._brain, Introductions)
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("Learn my voice.", "Talking about my day.")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(VOICES["rina"], ms=1500))
            await waiter.wait_done(1)
            t.feed(sp.identity, _speech(VOICES["rina"], ms=2000))
            await waiter.wait_done(2)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert brain.calls == []  # handled by Introductions


def _prove_unprepared_newcomer_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    from onmysayso_client import people as people_mod

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path)
    brain = RecordingBrain("from core")
    # Even with newcomers={} (empty!), Introductions handles unprepared names when accounts are unique.
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, people=_people_dict(profiles), wake_word="off")
    assert isinstance(core._brain, Introductions)
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("meet theo.")  # type: ignore[assignment]
    tts = RecordingTts()
    core._tts = tts

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(VOICES["rina"], ms=1500))
            await waiter.wait_done(1)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert brain.calls == []
    assert any("Hi Theo" in s for s in tts.spoken)


def _prove_confirmation_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("Delete that?")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("Librarian, delete timer", "yes")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(2)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert [c["text"] for c in brain.calls] == ["delete timer", "yes"]


def _prove_games_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("Your turn.")
    brain.flags = (True, False)
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    core._game_timeout_s = 0.05
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("start game")  # type: ignore[assignment]
    tts = RecordingTts()
    core._tts = tts

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await _wait_until(lambda: sp.identity in brain.timeouts and "Time is up!" in tts.spoken)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert sp.identity in brain.timeouts and "Time is up!" in tts.spoken


def _prove_timers_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("ok")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    tts = RecordingTts()
    core._tts = tts

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            t.add_speaker(sp)
            await _wait_until(lambda: brain.notify_sink is not None)
            brain.notify_sink(sp.identity, "timer", "Your pasta timer is done.", "pasta", 60)
            await _wait_until(lambda: any("pasta timer" in s for s in tts.spoken))

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert any("pasta timer" in s for s in tts.spoken)


def _prove_announcements_receive_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("ok")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    tts = RecordingTts()
    core._tts = tts

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            t.add_speaker(sp)
            await _wait_until(lambda: brain.household_sink is not None)
            brain.household_sink(sp.identity, "ann-1", "Dinner is ready.", 60)
            await _wait_until(lambda: "Dinner is ready." in tts.spoken and (sp.identity, "ann-1", "playing") in brain.notify_states)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert "Dinner is ready." in tts.spoken
    assert (sp.identity, "ann-1", "playing") in brain.notify_states


def _prove_announcements_wait_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("ok")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    tts = RecordingTts()
    core._tts = tts
    core._stt = StubTranscriber("turn on the light")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            t.add_speaker(sp)
            await _wait_until(lambda: brain.household_sink is not None)
            t.feed(sp.identity, _sound(1.0, 0.6))  # speech that has not ended
            await _wait_until(lambda: bool(core._hears))
            brain.household_sink(sp.identity, "ann-1", "Dinner is ready.", 60)
            await asyncio.sleep(0.3)
            assert "Dinner is ready." not in tts.spoken
            t.feed(sp.identity, bytes(16 * 2000 * 2))
            await _wait_until(lambda: "Dinner is ready." in tts.spoken and bool(brain.calls))  # in either order

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert [c["text"] for c in brain.calls] == ["turn on the light"]


def _prove_simple_turn_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str, phrase: str) -> None:
    brain = RecordingBrain("ok")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber(phrase)  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert brain.calls and brain.calls[0]["text"] == phrase


def _prove_barge_in_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("This is a long reply that should be interrupted.")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off", barge_in=True)
    assert core._policy is not None and core._policy.barge_in(Speaker("a", Tier.ADULT), playing=True, speaking=True, speech_ms=500, played_ms=1000)


def _prove_followup_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("It is sunny.")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="required")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("Librarian, weather", "and tomorrow")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(2)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert [c["text"] for c in brain.calls] == ["weather", "and tomorrow"]
    assert brain.calls[0]["kw"].get("turn_source") == "wake"
    assert brain.calls[1]["kw"].get("turn_source") == "followup"


def _prove_talk_button(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    """The button (or talk key) of the real session, on that app's own fake hardware: heard and answered with no wake word."""
    app = "esphome-satellite" if sat == "esphome" else "local-satellite"
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "apps" / app / "tests"))
    brain = RecordingBrain("ok")
    phrase = "what time is it"

    async def esphome() -> None:
        from espfakes import FakeDevice, Stt, Tts, config, noise, until

        dev = FakeDevice()
        session = EspSession(config(), environ={}, stt=Stt(phrase), tts=Tts(), brain=brain, vad_factory=_DummyVad,
                             make_client=dev.client, retry_s=0.02)
        task = asyncio.create_task(session.run())
        try:
            await until(lambda: session.transport.problem != "connecting")
            await dev.wake(None)  # the button: no wake word
            await dev.say(noise(0.7))
            await until(lambda: bool(brain.calls))
        finally:
            session.quit()
            await asyncio.wait_for(task, 10)

    async def local() -> None:
        from satfakes import FakeRoom, Stt, Tts, config, noise, parts, until

        room = FakeRoom()
        session = LocalSession(config(), room, stt=Stt(phrase), tts=Tts(), brain=brain, **parts())
        task = asyncio.create_task(session.run())
        try:
            await until(lambda: session.transport.audio.up)
            await session.press()
            room.speak(np.concatenate([noise(0.6, 0.2), np.zeros(16000, "<i2")]))
            await until(lambda: bool(brain.calls))
        finally:
            session.quit()
            await asyncio.wait_for(task, 5)

    asyncio.run(esphome() if sat == "esphome" else local())
    assert brain.calls[0]["text"] == phrase
    assert "turn_source" not in brain.calls[0]["kw"]  # a press: the core is not asked whether it was meant for it


def _prove_wake_joined_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, RecordingBrain(), wake_word="required", wake_phrases=["say so"])
    assert core._gate.admit("u1", "SaySo, turn on the light", b"").text == "turn on the light"
    assert core._gate.admit("u2", "Sayso, what time is it", b"").text == "what time is it"
    assert core._gate.admit("u3", "So what", b"").action == "drop"
    assert core._gate.admit("u4", "I say so often", b"").action == "drop"


def _prove_wake_stripped_always(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("ok")
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    core._gate.set_mode("always")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("Librarian, what time is it?")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert brain.calls[0]["text"] == "what time is it?"


def _prove_wake_by_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain("Switched.")
    brain.mode_requests = ["always"]
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="required")
    assert core._gate.switchable is True
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("Librarian, stop needing the wake word")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert core.listening_mode == "always"


def _prove_debug_recording(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    rec = tmp_path / "rec"
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(rec), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": RINA_ACCT}
    if sat == "matrix_call":
        cfg = _lk_cfg()
        status = check_recording(env, cfg=cfg, create=True)
        assert status.enabled and (rec.stat().st_mode & 0o777) == 0o700
        return
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, RecordingBrain(), env=env)
    assert core is not None
    # House satellites wire recording via Recorder (esphome/local) or VoiceCore.
    if sat == "esphome":
        s = _esp_session(tmp_path, RecordingBrain(), env=env)
        assert s.transport.recorder is not None
        s.transport.recorder.close()
    elif sat == "local":
        s = _local_session(tmp_path, RecordingBrain(), env=env)
        assert s.recording is True
        if s._recorder is not None:
            s._recorder.close()


def _prove_spoken_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    brain = RecordingBrain(SPOKEN_ERRORS["core_down"])
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    tts = RecordingTts()
    core._tts = tts
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("hello")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            t.feed(sp.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert SPOKEN_ERRORS["core_down"] in tts.spoken


def _prove_talking_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    """A slow answer ends for the next request. In a room that takes the wake phrase or the asker's own voice: a remark there may be
    the television's."""
    given_up: list[str] = []
    slow_entered = asyncio.Event()
    slow_release = asyncio.Event()

    class Slow(RecordingBrain):
        async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess, **kw: Any) -> str:
            self.calls.append({"text": text, "access": access, "kw": kw})
            if text == "tell me about the tides":
                slow_entered.set()
                try:
                    await slow_release.wait()
                except asyncio.CancelledError:
                    given_up.append(text)
                    raise
            return f"About: {text}"

    brain = Slow()
    core = _wire_for_satellite(monkeypatch, tmp_path, sat, brain, wake_word="off")
    core._gate = WakeGate(TranscriptWakeDetector(("librarian",)), mode="always")
    sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
    core._stt = StubTranscriber("tell me about the tides", "it is late already", "Librarian, what time is it")  # type: ignore[assignment]
    decisions: list[bool] = []
    orig_takes_over = core._takes_over

    async def tracked_takes_over(*args: Any, **kw: Any) -> bool:
        took_over = await orig_takes_over(*args, **kw)
        decisions.append(took_over)
        return took_over

    core._takes_over = tracked_takes_over  # type: ignore[method-assign]

    async def run() -> None:
        t = RosterTransport([sp])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(sp)
            try:
                t.feed(sp.identity, _speech(1.0, ms=600))
                await asyncio.wait_for(slow_entered.wait(), 5.0)
                t.feed(sp.identity, _speech(1.0, ms=600))
                if sat == "matrix_call":
                    await _wait_until(lambda: given_up == ["tell me about the tides"])
                else:
                    await _wait_until(lambda: bool(decisions))
                    assert decisions == [False]
                assert given_up == (["tell me about the tides"] if sat == "matrix_call" else [])
                t.feed(sp.identity, _speech(1.0, ms=600))
                await _wait_until(lambda: any(c["text"] == "what time is it" for c in brain.calls) and waiter.done >= 2)
            finally:
                slow_release.set()

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert given_up == ["tell me about the tides"] and brain.calls[-1]["text"] == "what time is it"


class _HelloCaptureWS:
    """In-memory fake aiohttp WebSocket capturing ``hello`` without opening any socket."""

    def __init__(self, hellos: list[dict[str, Any]]) -> None:
        self._hellos = hellos
        self._q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.closed = False
        self._response = SimpleNamespace(
            history=(),
            connection=SimpleNamespace(
                transport=SimpleNamespace(get_extra_info=lambda name: ("127.0.0.1", 1234) if name == "peername" else None)
            ),
        )

    async def send_str(self, raw: str) -> None:
        import json

        msg = json.loads(raw)
        if msg.get("type") == "hello":
            self._hellos.append(msg)
            self._q.put_nowait({
                "type": "hello.ok", "protocol": 1, "session": "s-test",
                "mode": "normal", "guest": False, "child": False, "limits": {},
                "features": ["speaker_attestation"],
            })
        elif msg.get("type") == "speaker.identify":
            self._q.put_nowait({
                "type": "speaker.state", "account": msg["account"],
                "state": "identified", "reason": "identified",
            })

    async def receive(self) -> Any:
        import json

        import aiohttp

        item = await self._q.get()
        if item is None:
            return SimpleNamespace(type=aiohttp.WSMsgType.CLOSE, data=None)
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(item))

    async def close(self) -> None:
        self.closed = True
        self._q.put_nowait(None)


class _HelloCaptureSession:
    def __init__(self) -> None:
        self.hellos: list[dict[str, Any]] = []
        self.trust_env = False
        self._default_proxy = None
        self.closed = False

    async def ws_connect(self, *_a: Any, **_kw: Any) -> _HelloCaptureWS:
        return _HelloCaptureWS(self.hellos)

    async def close(self) -> None:
        self.closed = True


def _prove_books_here(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    """Drive each client's real entry point (for Matrix: ``CallSession.run``), check what ``hello.capabilities``
    the core was told, and verify that stream output is actually wired and plays. The whole way from a book
    server: ``apps/livekit-agent/tests/test_call_media.py``."""
    from esphome_satellite import session as esp_mod
    from livekit_agent import matrix_call, room_agent
    from local_satellite import session as local_mod

    orig_brain = CoreBrain

    async def run() -> None:
        ws_sess = _HelloCaptureSession()
        created: list[CoreBrain] = []

        def make_brain(*a: Any, **kw: Any) -> CoreBrain:
            b = orig_brain(*a, session=ws_sess, **kw)  # type: ignore[arg-type]
            created.append(b)
            return b

        tone = np.full(4800, 9000, "<i2").tobytes()
        valid_path = "/stream/" + "a" * 24

        if sat == "esphome":
            told: list[str] = []
            controls: list[tuple[str, int | None]] = []
            errors: list[tuple[str, str, str | None]] = []

            class FakeDevice:
                muted = False
                up = True

                def __init__(self) -> None:
                    self.on_media: Callable[[str], None] = lambda _s: None

                async def run(self, transport: Any) -> None:
                    await transport._over.wait()

                async def wake_words_on(self, _on: bool) -> None:
                    return None

                def event(self, *_a: Any, **_kw: Any) -> None:
                    return None

                def play_media_url(self, url: str) -> None:
                    told.append(url)

                def control_media(self, action: str, vol: int | None = None) -> None:
                    controls.append((action, vol))

            monkeypatch.setattr(esp_mod, "CoreBrain", make_brain)
            raw_esp: dict[str, Any] = {
                "device": {"host": "127.0.0.1", "wake_word": "okay_nabu"},
                "room": {"name": "kitchen", "kind": "private", "account": RINA_ACCT},
                "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "kitchen-voice", "token_env": "ESP_TOKEN"},
                "stt": {"host": "127.0.0.1", "port": 1},
                "tts": {"host": "127.0.0.1", "port": 2},
            }
            fake_dev = FakeDevice()
            sess = EspSession(
                parse_esphome(raw_esp), environ={"ESP_TOKEN": "tok"},
                stt=StubTranscriber(), tts=RecordingTts(), vad_factory=_DummyVad, stand_in=fake_dev,
            )
            task = asyncio.create_task(sess.run())
            try:
                await _wait_until(lambda: bool(ws_sess.hellos))
                assert ws_sess.hellos[-1].get("capabilities") == {"audio_out": ["stream"]}
                client = created[0]._client_for(RINA_ACCT)
                client.report_stream_state = lambda sid, st, _pos=None, _vol=None, detail=None: errors.append((sid, st, detail))  # type: ignore[method-assign]
                # Loopback URL with no stream_url must be refused with a clear sentence.
                client._dispatch_stream_play({"type": "stream.play", "stream_id": "st-loop", "url": valid_path, "kind": "audiobook", "title": "The Quiet Harbour"})
                assert told == []
                assert errors and errors[-1][1] == "error" and "loopback" in (errors[-1][2] or "").lower()
                assert "stream_url" in (errors[-1][2] or "")
                # State callback was bound automatically by the shared wiring.
                assert fake_dev.on_media == created[0].stream_url_state
            finally:
                sess.quit()
                await asyncio.wait_for(task, 5)
            # After Session.run() exits, state callback is unbound.
            assert fake_dev.on_media != created[0].stream_url_state

            # Configured reachable stream_url is handed to the device via the real Session.run() wiring.
            ws_sess_lan = _HelloCaptureSession()
            created_lan: list[CoreBrain] = []
            monkeypatch.setattr(esp_mod, "CoreBrain", lambda *a, **kw: (b := orig_brain(*a, session=ws_sess_lan, **kw), created_lan.append(b))[0])  # type: ignore[arg-type]
            raw_esp["core"]["stream_url"] = "http://192.0.2.10:18765"
            fake_dev_lan = FakeDevice()
            sess_lan = EspSession(
                parse_esphome(raw_esp), environ={"ESP_TOKEN": "tok"},
                stt=StubTranscriber(), tts=RecordingTts(), vad_factory=_DummyVad, stand_in=fake_dev_lan,
            )
            task_lan = asyncio.create_task(sess_lan.run())
            try:
                await _wait_until(lambda: bool(ws_sess_lan.hellos))
                assert ws_sess_lan.hellos[-1].get("capabilities") == {"audio_out": ["stream"]}
                client_lan = created_lan[0]._client_for(RINA_ACCT)
                client_lan._dispatch_stream_play({"type": "stream.play", "stream_id": "st-lan", "url": valid_path, "kind": "audiobook", "title": "The Quiet Harbour", "volume": 55})
                assert told == ["http://192.0.2.10:18765" + valid_path]
                assert controls == [("volume", 55)]
            finally:
                sess_lan.quit()
                await asyncio.wait_for(task_lan, 5)
            return

        if sat == "local":
            from local_satellite.audio_io import DeviceInfo

            class FakeAudioStream:
                latency_s = 0.01
                active = True

                def close(self) -> None:
                    self.active = False

            class FakeAudioBackend:
                def devices(self) -> list[DeviceInfo]:
                    return [
                        DeviceInfo(0, "Desk Mic", 1, 0, 24000),
                        DeviceInfo(1, "Desk Speaker", 0, 2, 24000),
                    ]

                def open_input(self, *_a: Any, **_kw: Any) -> FakeAudioStream:
                    return FakeAudioStream()

                def open_output(self, *_a: Any, **_kw: Any) -> FakeAudioStream:
                    return FakeAudioStream()

            monkeypatch.setattr(local_mod, "CoreBrain", make_brain)
            raw_loc: dict[str, Any] = {
                "device": {"input": "Desk Mic", "output": "Desk Speaker"},
                "room": {"name": "office", "kind": "private", "account": RINA_ACCT},
                "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "office-sat", "token_env": "SAT_TOKEN"},
                "stt": {"host": "127.0.0.1", "port": 1},
                "tts": {"host": "127.0.0.1", "port": 2},
            }
            sess_l = LocalSession(
                parse_local(raw_loc), FakeAudioBackend(), environ={"SAT_TOKEN": "tok"},  # type: ignore[arg-type]
                spotter=object(), stt=StubTranscriber(), tts=RecordingTts(), vad_factory=_DummyVad,  # type: ignore[arg-type]
            )
            task = asyncio.create_task(sess_l.run())
            try:
                await _wait_until(lambda: bool(ws_sess.hellos))
                assert ws_sess.hellos[-1].get("capabilities") == {"audio_out": ["stream"]}
                audio = sess_l.transport.audio
                client = created[0]._client_for(RINA_ACCT)
                assert client._stream_player is not None
                queue = client._stream_player.start("st-1", content_type="audio/pcm")
                queue.push(tone)
                queue.finish()
                await _wait_until(lambda: any(audio._stream_playout.take(2400)))
            finally:
                sess_l.quit()
                await asyncio.wait_for(task, 5)
            return

        # matrix_call: drive CallSession.run() — the real Matrix call join path.
        monkeypatch.setattr(room_agent, "CoreBrain", make_brain)
        monkeypatch.setattr(room_agent, "WyomingSTT", lambda *a, **k: StubTranscriber())
        monkeypatch.setattr(room_agent, "WyomingTTS", lambda *a, **k: StubSynthesizer())
        monkeypatch.setattr(room_agent, "voice_gate_for", lambda _cfg: None)
        monkeypatch.setenv("CORE_TOKEN", "tok")
        cfg = _lk_cfg()
        mcfg = parse_matrix({
            "matrix": {
                "homeserver_url": "https://m.example.test", "user_id": BOT_ID, "device_id": BOT_DEV,
                "rooms": [ROOM_ID], "allow_unencrypted_rooms": True, "sfu_url": "ws://192.0.2.10:7880",
            }
        })

        class CallMatrixClient:
            async def room_state(self, _room_id: str) -> list[dict[str, Any]]:
                return [{"type": "m.room.power_levels", "state_key": "", "content": {"users": {BOT_ID: 100}, "events": {}}}]

            async def livekit_token(self, *_a: Any) -> str:
                return "jwt"

            async def supports_delayed_events(self) -> bool:
                return False

            async def send_state(self, *_a: Any) -> None:
                return None

        class FakeRoom:
            def __init__(self) -> None:
                self.remote_participants: dict[str, Any] = {}
                self.local_participant = SimpleNamespace(publish_track=lambda *_a: asyncio.sleep(0))

            def on(self, *_a: Any) -> None:
                return None

            def off(self, *_a: Any) -> None:
                return None

            async def disconnect(self) -> None:
                return None

        class FakeSource:
            def __init__(self, _rate: int, _ch: int) -> None:
                self.queued_duration = 0.0
                self.sent = bytearray()

            async def capture_frame(self, frame: Any) -> None:
                self.sent += bytes(frame.data)

            async def aclose(self) -> None:
                return None

        async def fake_connect(_url: str, _jwt: str, _enc: Any) -> FakeRoom:
            return FakeRoom()

        ids = matrix_call.MatrixIdentities(CallMatrixClient(), ROOM_ID, cfg.participants, (BOT_ID, BOT_DEV), 0.1)  # type: ignore[arg-type]
        call = matrix_call.CallSession(
            cfg, mcfg, CallMatrixClient(), ROOM_ID, ids, room_agent.build_core, connect=fake_connect,  # type: ignore[arg-type]
        )
        call._transport_kwargs = {"audio_source": FakeSource, "make_track": lambda _n, _s: None}
        task = asyncio.create_task(call.run())
        try:
            await _wait_until(lambda: call.joined and bool(created))
            assert await created[0].ensure_connected(RINA_ID) is None
            assert ws_sess.hellos[-1].get("capabilities") == {"audio_out": ["stream"]}
            client = created[0]._client_for(RINA_ID)
            assert client._stream_player is not None
            queue = client._stream_player.start("st-1", content_type="audio/pcm")
            queue.push(tone)
            queue.finish()
            assert call._transport is not None
            await _wait_until(lambda: any(call._transport._source.sent))
        finally:
            call.stop.set()
            await asyncio.wait_for(task, 5)

    asyncio.run(run())


def _prove_legacy_call_reply(_monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> None:
    client = _FakeMatrixClient()
    w = Watcher(_lk_cfg(), parse_matrix({"matrix": {"homeserver_url": "https://m.example.test", "user_id": BOT_ID, "device_id": BOT_DEV, "rooms": [ROOM_ID]}}),
                client, lambda cfg, room="": None)  # type: ignore[arg-type]
    ev = {"type": "m.call.invite", "sender": RINA_ID, "content": {"call_id": "c1"}}
    asyncio.run(w.handle_legacy_calls(ROOM_ID, [ev, ev]))
    assert client.posted == [(ROOM_ID, LEGACY_CALL_NOTICE, False)]


def _prove_chat_basic(_mp: pytest.MonkeyPatch, _tp: Path, text: str) -> None:
    c, b = asyncio.run(_chat_turn(text))
    assert c.posted == [(ROOM_ID, "re: " + text, False)] and b.calls[0]["text"] == text


def _prove_chat_unknown(_mp: pytest.MonkeyPatch, _tp: Path) -> None:
    c, b = asyncio.run(_chat_turn("hi", sender="@stranger:example.test"))
    assert b.calls == [] and c.posted == []


def _prove_chat_timer(_mp: pytest.MonkeyPatch, _tp: Path) -> None:
    c, _ = asyncio.run(_chat_turn("set a timer", after=lambda _cl, br: br.notify_sink(RINA_ID, "timer", "Timer done.", None, 60)))
    assert c.posted[-1] == (ROOM_ID, "Timer done.", True)


def _prove_chat_solo(_mp: pytest.MonkeyPatch, _tp: Path) -> None:
    _c, b = asyncio.run(_chat_turn("what time is it"))
    assert "turn_source" not in b.calls[0]["kw"]


def _prove_chat_error(_mp: pytest.MonkeyPatch, _tp: Path) -> None:
    c, _ = asyncio.run(_chat_turn("hi", brain=RecordingBrain(SPOKEN_ERRORS["core_down"])))
    assert c.posted == [(ROOM_ID, SPOKEN_ERRORS["core_down"], False)]


class _FakeWyoming:
    """Both speech servers in memory, for the core's own Wyoming clients. ``heard`` is what is recognized."""

    def __init__(self, heard: str) -> None:
        self.heard, self.sound, self.said = heard, bytearray(), list[str]()

    def __call__(self, _host: str, _port: int) -> Any:
        replies: list[Any] = []
        fake = self

        class Client:
            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *_exc: object) -> None:
                return None

            async def write_event(self, event: Any) -> None:
                if AudioChunk.is_type(event.type):
                    fake.sound += AudioChunk.from_event(event).audio
                elif AudioStop.is_type(event.type):
                    replies.append(Transcript(text=fake.heard).event())
                elif Synthesize.is_type(event.type):
                    fake.said.append(Synthesize.from_event(event).text)
                    replies.extend(e.event() for e in (AudioStart(rate=16000, width=2, channels=1),
                                                       AudioChunk(rate=16000, width=2, channels=1, audio=bytes(640)), AudioStop()))

            async def read_event(self) -> Any:
                return replies.pop(0) if replies else None

        return Client()


class _WebChat:
    """The chat model: calls ``set_timer`` when asked for a timer, else answers."""

    name = "local:stub"

    def __init__(self) -> None:
        self.asked = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_kw: Any) -> Any:
        self.asked += 1
        asked = str(next(m["content"] for m in reversed(messages) if m["role"] == "user"))
        if "timer" in asked and not any(m["role"] == "tool" for m in messages):
            assert "set_timer" in [t["function"]["name"] for t in tools]
            yield ("calls", [{"id": "c1", "name": "set_timer", "args": {"seconds": 1}}])
        else:
            yield ("text", "Right you are.")


async def _web_voice_turn(tmp_path: Path, heard: str, *, user: str | None, until: str = "reply.done") -> tuple[list[Any], _FakeWyoming, _WebChat]:
    """One press of the page's button against the real core: sound in, no made-up transcript anywhere."""
    hh = parse_household({
        "version": 1, "state_dir": str(tmp_path / "state"), "turn_deadline_s": 5, "time_scale": 0.05,  # a one second timer fires at once
        "devices": [{"device_id": "web-page", "token_sha256": hashlib.sha256(b"page-token").hexdigest(), "user": user,
                     "ceiling": "adult" if user else "unknown"}],
        "llm": {"url": "http://127.0.0.1:9", "model": "stub"}, "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
        "decisions": {"router": "off"},
        "stt": {"host": "127.0.0.1", "port": 1}, "tts": {"host": "127.0.0.1", "port": 2, "sample_rate": 16000},
    })
    cfg = build_household_config(hh)
    assert cfg.brain is not None
    wyoming, chat = _FakeWyoming(heard), _WebChat()
    cfg.brain._local_llm = chat
    cfg.speech._client_factory = wyoming  # type: ignore[union-attr]
    app = web_server.create_app(cfg)
    inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    sent: list[Any] = []
    await inbox.put({"type": "websocket.connect"})
    for message in (
        {"type": "hello", "protocol": 1, "device_id": "web-page", "token": "page-token", "client_kind": "web",
         "capabilities": {"audio_out": ["pcm16le"], "notify": ["timer"]}},
        {"type": "turn.start", "turn_id": "t-1", "input": "audio"},
    ):
        await inbox.put({"type": "websocket.receive", "text": json.dumps(message)})
    await inbox.put({"type": "websocket.receive", "bytes": _sound(1, 1.0)})
    await inbox.put({"type": "websocket.receive", "text": json.dumps({"type": "turn.end", "turn_id": "t-1"})})
    done = asyncio.Event()

    async def send(msg: dict[str, Any]) -> None:
        if msg["type"] == "websocket.send":
            sent.append(json.loads(msg["text"]) if msg.get("text") else msg["bytes"])
            if msg.get("text") and sent[-1]["type"] == until:
                done.set()

    scope = {"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "client": ("127.0.0.1", 1234), "scheme": "ws"}
    await cfg.brain.startup()
    try:
        task = asyncio.create_task(app(scope, inbox.get, send))
        await asyncio.wait_for(done.wait(), 10)
        await inbox.put({"type": "websocket.disconnect"})
        await asyncio.wait_for(task, 5)
    finally:
        await cfg.brain.shutdown()
    return sent, wyoming, chat


def _web_messages(sent: list[Any], type_: str) -> list[dict[str, Any]]:
    return [f for f in sent if isinstance(f, dict) and f["type"] == type_]


def _prove_web_unknown(_mp: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent, wyoming, chat = asyncio.run(_web_voice_turn(tmp_path, "what time is it", user=None))
    assert [f["guest"] for f in _web_messages(sent, "mode")][-1] is True
    assert [f["text"] for f in _web_messages(sent, "transcript.final")] == ["what time is it"]
    assert chat.asked == 1 and wyoming.sound and wyoming.said and any(isinstance(f, bytes) for f in sent)


def _prove_web_timer(_mp: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent, _wyoming, _chat = asyncio.run(_web_voice_turn(tmp_path, "set a timer for one second", user="Rina", until="notify"))
    assert _web_messages(sent, "notify")[0]["kind"] == "timer"


def _prove_web_privacy(_mp: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent, _wyoming, _chat = asyncio.run(_web_voice_turn(tmp_path, "off the record, what time is it", user="Rina"))
    assert [f["mode"] for f in _web_messages(sent, "mode")][-1] == "off_the_record"


ProofFn = Callable[[pytest.MonkeyPatch, Path], None]

def _prove_version_handshake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    """Every satellite using CoreBrain automatically carries a BuildVersion into hello."""
    import onmysayso_client.core_brain as cb_mod
    from onmysayso_protocol.version import BuildVersion

    want = BuildVersion("abcdef1234", "2026-12-31")
    monkeypatch.setattr(cb_mod, "read_version", lambda: want)
    if sat == "esphome":
        raw: dict[str, Any] = {
            "device": {"host": "127.0.0.1", "wake_word": "okay_nabu"},
            "room": {"name": "kitchen", "kind": "private", "account": RINA_ACCT},
            "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "kitchen-voice", "token_env": "ESP_TOKEN"},
            "stt": {"host": "127.0.0.1", "port": 1},
            "tts": {"host": "127.0.0.1", "port": 2},
        }
        sess = EspSession(parse_esphome(raw), environ={"ESP_TOKEN": "tok"}, stt=StubTranscriber(), tts=RecordingTts(), vad_factory=_DummyVad, stand_in=object())
        assert isinstance(sess._brain, CoreBrain) and sess._brain._version == want
    elif sat == "local":
        raw = {
            "device": {"input": "Desk Mic", "output": "Desk Speaker"},
            "room": {"name": "office", "kind": "private", "account": RINA_ACCT},
            "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "office-sat", "token_env": "SAT_TOKEN"},
            "stt": {"host": "127.0.0.1", "port": 1},
            "tts": {"host": "127.0.0.1", "port": 2},
        }
        sess_l = LocalSession(parse_local(raw), _DummyRoom(), environ={"SAT_TOKEN": "tok"}, spotter=object(), stt=StubTranscriber(), tts=RecordingTts(), vad_factory=_DummyVad)  # type: ignore[arg-type]
        assert isinstance(sess_l._brain, CoreBrain) and sess_l._brain._version == want
    elif sat == "matrix_call":
        from livekit_agent import room_agent

        monkeypatch.setattr(room_agent, "WyomingSTT", lambda *a, **k: StubTranscriber())
        monkeypatch.setattr(room_agent, "WyomingTTS", lambda *a, **k: StubSynthesizer())
        monkeypatch.setattr(room_agent, "voice_gate_for", lambda _cfg: None)
        core = room_agent.build_core(_lk_cfg(), environ={"CORE_TOKEN": "tok"}, room=ROOM_ID)
        assert isinstance(core._brain, CoreBrain) and core._brain._version == want
    elif sat == "matrix_chat":
        from livekit_agent import matrix_main

        monkeypatch.setenv("CORE_TOKEN", "tok")
        mcfg = parse_matrix(
            {
                "matrix": {
                    "homeserver_url": "http://127.0.0.1:1",
                    "user_id": BOT_ID,
                    "device_id": BOT_DEV,
                    "rooms": [ROOM_ID],
                }
            },
            {},
        )
        chats = matrix_main.text_chats(_lk_cfg(), mcfg, _FakeMatrixClient())  # type: ignore[arg-type]
        assert chats is not None
        brain = chats._brain_for(ROOM_ID)
        assert isinstance(brain, CoreBrain) and brain._version == want
    else:
        raise AssertionError(sat)


class _Hosted:
    """A hosted voice's HTTP answer: half a second of one level, so its audio cannot be taken for the local stub's."""

    def __init__(self, asked: list[str]) -> None:
        self.asked = asked

    def __call__(self, req: Any, timeout: float) -> Any:
        self.asked.append(json.loads(req.data)["text"])
        return io.BytesIO(np.full(12000, 1234, "<i2").tobytes())


def _prove_hosted_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sat: str) -> None:
    """The real wiring of the satellite with [hosted_voice] set: a reply goes to the provider, one the core marked as
    staying home is spoken by the local voice and nothing of it is sent, and with no [tts] the provider says both."""
    asked: list[str] = []
    monkeypatch.setattr(hosted_tts, "no_redirect_opener", _Hosted(asked))
    for kept, local_voice, reply in ((False, True, "The weather is fine."), (True, True, "Your secret is safe."),
                                     (True, False, "Nobody at home says this.")):
        class Marking(RecordingBrain):
            accepts_voice_permit = True

            async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess, *, mark: bool = kept, **kw: Any) -> str:
                kw.pop("voice_permit").note(mark)
                return await super().reply(text, history, access, **kw)

        brain = Marking(reply)
        section = {"provider": "elevenlabs"}
        env = {"ELEVENLABS_API_KEY": "fake-key"}
        if sat == "esphome":
            core = _esp_session(tmp_path, brain, env=env, hosted=section, local_voice=local_voice).core
        elif sat == "local":
            core = _local_session(tmp_path, brain, env=env, wake="off", hosted=section, local_voice=local_voice).core
        else:
            from livekit_agent import room_agent

            monkeypatch.setattr(room_agent, "CoreBrain", lambda *a, _b=brain, **k: _b)
            monkeypatch.setattr(room_agent, "WyomingSTT", lambda *a, **k: StubTranscriber())
            monkeypatch.setattr(room_agent, "WyomingTTS", lambda *a, **k: RecordingTts())
            monkeypatch.setattr(room_agent, "voice_gate_for", lambda _cfg: None)
            core = room_agent.build_core(_lk_cfg(wake_word="off", hosted=section, local_voice=local_voice), environ={"CORE_TOKEN": "tok", **env}, room=ROOM_ID)
        core._gate.set_mode("always")
        local = core._tts._local  # type: ignore[attr-defined]
        assert (local is not None) is local_voice
        sp = Speaker(RINA_ID if sat == "matrix_call" else RINA_ACCT, Tier.ADULT)
        core._stt = StubTranscriber("hello")  # type: ignore[assignment]

        async def run(core: VoiceCore = core, sp: Speaker = sp) -> None:
            t = RosterTransport([sp])

            async def script() -> None:
                waiter = _TurnWaiter(core)
                t.add_speaker(sp)
                t.feed(sp.identity, _speech(1.0, ms=600))
                await waiter.wait_done(1)

            await _drive_core(core, t, script)

        before = len(asked)
        asyncio.run(run())
        if not local_voice:
            assert len(asked) == before + 1 and asked[-1].endswith(reply) and "at home" in asked[-1], (sat, asked[before:])
            continue
        assert asked[before:] == ([] if kept else [reply]), (sat, kept)
        assert (reply in local.spoken) is kept, (sat, kept)


PROOFS: dict[tuple[str, str], ProofFn] = {}
for _sat in ("esphome", "local", "matrix_call"):
    PROOFS[("introductions", _sat)] = lambda mp, tp, s=_sat: _prove_voice_intro(mp, tp, s)
    PROOFS[("voice_recognition", _sat)] = lambda mp, tp, s=_sat: _prove_voice_recognition(mp, tp, s)
    PROOFS[("unknown_speaker", _sat)] = lambda mp, tp, s=_sat: _prove_unknown_speaker_voice(mp, tp, s)
    PROOFS[("who_am_i", _sat)] = lambda mp, tp, s=_sat: _prove_who_am_i_voice(mp, tp, s)
    PROOFS[("learning_more", _sat)] = lambda mp, tp, s=_sat: _prove_learning_more_voice(mp, tp, s)
    PROOFS[("unprepared_newcomer", _sat)] = lambda mp, tp, s=_sat: _prove_unprepared_newcomer_voice(mp, tp, s)
    PROOFS[("confirmation", _sat)] = lambda mp, tp, s=_sat: _prove_confirmation_voice(mp, tp, s)
    PROOFS[("multi_person_games", _sat)] = lambda mp, tp, s=_sat: _prove_games_voice(mp, tp, s)
    PROOFS[("timers_alarms_reminders", _sat)] = lambda mp, tp, s=_sat: _prove_timers_voice(mp, tp, s)
    PROOFS[("announcements_receive", _sat)] = lambda mp, tp, s=_sat: _prove_announcements_receive_voice(mp, tp, s)
    PROOFS[("announcements_wait_for_commands", _sat)] = lambda mp, tp, s=_sat: _prove_announcements_wait_voice(mp, tp, s)
    PROOFS[("barge_in", _sat)] = lambda mp, tp, s=_sat: _prove_barge_in_voice(mp, tp, s)
    PROOFS[("followup_listening", _sat)] = lambda mp, tp, s=_sat: _prove_followup_voice(mp, tp, s)
    if _sat != "matrix_call":
        PROOFS[("talk_button", _sat)] = lambda mp, tp, s=_sat: _prove_talk_button(mp, tp, s)
    PROOFS[("wake_phrase_joined_words", _sat)] = lambda mp, tp, s=_sat: _prove_wake_joined_voice(mp, tp, s)
    PROOFS[("wake_word_stripped_in_always", _sat)] = lambda mp, tp, s=_sat: _prove_wake_stripped_always(mp, tp, s)
    PROOFS[("debug_recording", _sat)] = lambda mp, tp, s=_sat: _prove_debug_recording(mp, tp, s)
    PROOFS[("spoken_errors", _sat)] = lambda mp, tp, s=_sat: _prove_spoken_errors(mp, tp, s)
    PROOFS[("talking_on", _sat)] = lambda mp, tp, s=_sat: _prove_talking_on(mp, tp, s)
    PROOFS[("books_on_this_device", _sat)] = lambda mp, tp, s=_sat: _prove_books_here(mp, tp, s)
    PROOFS[("hosted_voice", _sat)] = lambda mp, tp, s=_sat: _prove_hosted_voice(mp, tp, s)

for _sat in ("esphome", "local"):
    PROOFS[("person_presence_routing", _sat)] = lambda mp, tp, s=_sat: _prove_simple_turn_voice(mp, tp, s, "tell rina dinner is ready")
for _sat in ("esphome", "matrix_call"):
    PROOFS[("wake_word_by_voice", _sat)] = lambda mp, tp, s=_sat: _prove_wake_by_voice(mp, tp, s)

PROOFS[("legacy_call_invite_reply", "matrix_call")] = _prove_legacy_call_reply
for _sat in ("esphome", "local", "matrix_call", "matrix_chat"):
    PROOFS[("version_handshake", _sat)] = lambda mp, tp, s=_sat: _prove_version_handshake(mp, tp, s)

PROOFS[("unknown_speaker", "matrix_chat")] = _prove_chat_unknown
PROOFS[("who_am_i", "matrix_chat")] = lambda mp, tp: _prove_chat_basic(mp, tp, "who am I")
PROOFS[("confirmation", "matrix_chat")] = lambda mp, tp: _prove_chat_basic(mp, tp, "yes, delete it")
PROOFS[("timers_alarms_reminders", "matrix_chat")] = _prove_chat_timer
PROOFS[("followup_listening", "matrix_chat")] = lambda mp, tp: _prove_chat_basic(mp, tp, "and tomorrow?")
PROOFS[("solo_call_addressing", "matrix_chat")] = _prove_chat_solo
PROOFS[("spoken_errors", "matrix_chat")] = _prove_chat_error

PROOFS[("unknown_speaker", "web")] = _prove_web_unknown
PROOFS[("timers_alarms_reminders", "web")] = _prove_web_timer
PROOFS[("privacy_phrases", "web")] = _prove_web_privacy


# ---------------------------------------------------------------------------------------------------------------
# Matrix tests and ratchets
# ---------------------------------------------------------------------------------------------------------------


def test_parity_table_shape_and_every_yes_has_a_proof():
    assert PARITY
    for feature, row in PARITY.items():
        assert set(row) == set(SATELLITES), f"{feature}: columns mismatch"
        for sat, cell in row.items():
            assert isinstance(cell, str) and cell.strip(), f"{feature}/{sat}: empty cell"
            if cell == "yes" or cell.startswith("yes ("):
                assert (feature, sat) in PROOFS, f"{feature}/{sat}: marked {cell!r} with no executable proof"
            else:
                assert (feature, sat) not in PROOFS, f"{feature}/{sat}: has proof but cell is {cell!r}"


def test_new_shared_voice_core_and_core_brain_features_must_be_in_the_table():
    actual_params = set(inspect.signature(VoiceCore.__init__).parameters) - {"self"}
    unknown_params = actual_params - set(KNOWN_VOICE_CORE_PARAMS)
    assert not unknown_params, f"new VoiceCore parameter(s) not listed in parity table: {sorted(unknown_params)}"
    for param, feat in KNOWN_VOICE_CORE_PARAMS.items():
        assert feat == "core plumbing" or feat in PARITY, f"{param} maps to missing feature {feat}"

    brain_hooks = {
        name for name in dir(CoreBrain)
        if name.startswith(("accepts_", "set_", "take_")) and not name.startswith("__")
    }
    unknown_hooks = brain_hooks - set(KNOWN_CORE_BRAIN_HOOKS)
    assert not unknown_hooks, f"new CoreBrain hook(s) not listed in parity table: {sorted(unknown_hooks)}"
    for hook, feat in KNOWN_CORE_BRAIN_HOOKS.items():
        assert feat == "core plumbing" or feat in PARITY, f"{hook} maps to missing feature {feat}"


@pytest.mark.parametrize("feature,sat", sorted(PROOFS))
def test_satellite_parity_proof(feature: str, sat: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    PROOFS[(feature, sat)](monkeypatch, tmp_path)


# ---------------------------------------------------------------------------------------------------------------
# Focused unit tests for Parts B, C, and D
# ---------------------------------------------------------------------------------------------------------------


def test_wake_matches_joined_two_word_phrase_and_rejects_non_phrases():
    assert match_wake("SaySo, lights on", wake="say so") == "lights on"
    assert match_wake("Sayso what time is it", wake="say so") == "what time is it"
    assert match_wake("Hey SaySo, lights on", wake="say so") == "lights on"
    assert match_wake("Say so, lights on", wake="say so") == "lights on"
    assert match_wake("SaySo's lights on", wake="say so") == "lights on"
    assert match_wake("So what", wake="say so") is None
    assert match_wake("I say so often", wake="say so") is None
    assert match_wake("Say something", wake="say so") is None
    assert wake_exact("SaySo, lights on", wake="say so")
    assert wake_exact("Say so, lights on", wake="say so")
    assert not wake_exact("SaySo's lights on", wake="say so")
    assert not wake_exact("So what", wake="say so")
    det = TranscriptWakeDetector(("say so",))
    assert det.detect("SaySo, lights", b"") == WakeMatch("lights")
    assert det.detect("Sayso lights", b"") == WakeMatch("lights")
    assert det.detect("So what", b"") is None
    assert det.detect("I say so often", b"") is None


def test_call_voice_prints_do_not_affect_house_recognition(tmp_path: Path):
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    house_rina = np.array([1.0, 0.0, 0.0, 0.0])
    house_kael = np.array([0.0, 1.0, 0.0, 0.0])
    call_rina = np.array([0.0, 0.0, 1.0, 0.0])
    store.enroll("rina", Role.ADULT, [house_rina], channel=VoiceChannel.HOUSE)
    store.enroll("kael", Role.ADULT, [house_kael], channel=VoiceChannel.HOUSE)
    store.save(path)

    # Before learning in a call, CALL falls back to HOUSE prints.
    loaded = ProfileStore.load(path)
    assert loaded.scores(house_rina, channel=VoiceChannel.CALL)["rina"] == pytest.approx(1.0)

    # Learn a call print for rina (sounds like axis 2, totally different from house axis 0).
    loaded.enroll("rina", Role.ADULT, [call_rina], add=True, channel=VoiceChannel.CALL)
    loaded.save(path)

    again = ProfileStore.load(path)
    # In the HOUSE, the call print is NEVER used (axis 2 scores 0.0 against rina's house print).
    assert again.scores(call_rina, channel=VoiceChannel.HOUSE)["rina"] == pytest.approx(0.0)
    assert again.scores(house_rina, channel=VoiceChannel.HOUSE)["rina"] == pytest.approx(1.0)
    # In a CALL, rina's call print is used.
    assert again.scores(call_rina, channel=VoiceChannel.CALL)["rina"] == pytest.approx(1.0)
    # A person enrolled ONLY in a call does not appear in HOUSE scores at all.
    again.enroll("theo", Role.ADULT, [np.array([0.0, 0.0, 0.0, 1.0])], channel=VoiceChannel.CALL)
    assert "theo" not in again.scores(np.array([0.0, 0.0, 0.0, 1.0]), channel=VoiceChannel.HOUSE)
    assert again.scores(np.array([0.0, 0.0, 0.0, 1.0]), channel=VoiceChannel.CALL)["theo"] == pytest.approx(1.0)


def test_call_account_picker_never_widens_and_drops_child_on_parent_phone(tmp_path: Path):
    profiles = _make_profiles(tmp_path, include_maya=True)
    people = People(profiles, "campplus", {"rina": RINA_ACCT, "kael": KAEL_ACCT, "maya": MAYA_ACCT},
                    SOMEONE_ACCT, 0.4, 0.05, 0.0, children=("maya",))

    class StubInner:
        accepts_text = True
        accepts_defer = True

        def __init__(self, account: str, how: str, certain: bool) -> None:
            self.account, self.known_by, self.certain = account, KnownBy(how), certain

        async def pick(self, _pcm: bytes, **_kw: Any) -> str:
            return self.account

    async def run() -> None:
        parent = Speaker(RINA_ID, Tier.ADULT)
        kid_phone = Speaker(MAYA_ID, Tier.RESTRICTED)

        # Unknown voice -> falls back to authenticated account default (never more than today).
        p = CallAccountPicker(StubInner(SOMEONE_ACCT, "none", False), people, unknown_ceiling=Tier.RESTRICTED)
        assert await p.pick(b"", default_speaker=parent) == RINA_ID and p.ceiling is Tier.ADULT
        assert await p.pick(b"", default_speaker=kid_phone) == MAYA_ID and p.ceiling is Tier.RESTRICTED

        # Child speaking into parent's phone -> drops to child account & RESTRICTED.
        p = CallAccountPicker(StubInner(MAYA_ACCT, "voice", True), people, unknown_ceiling=Tier.RESTRICTED)
        assert await p.pick(b"", default_speaker=parent) == MAYA_ACCT and p.ceiling is Tier.RESTRICTED

        # Adult speaking into child's phone -> NEVER widens above RESTRICTED.
        p = CallAccountPicker(StubInner(KAEL_ACCT, "voice", True), people, unknown_ceiling=Tier.RESTRICTED)
        assert await p.pick(b"", default_speaker=kid_phone) == MAYA_ID and p.ceiling is Tier.RESTRICTED

        # Known other adult on parent's phone -> switches to that adult with ADULT.
        p = CallAccountPicker(StubInner(KAEL_ACCT, "voice", True), people, unknown_ceiling=Tier.RESTRICTED)
        assert await p.pick(b"", default_speaker=parent) == KAEL_ACCT and p.ceiling is Tier.ADULT

        # Unsure same-tier session -> keeps authenticated account default.
        p = CallAccountPicker(StubInner(KAEL_ACCT, "session", False), people, unknown_ceiling=Tier.RESTRICTED)
        assert await p.pick(b"", default_speaker=parent) == RINA_ID and p.ceiling is Tier.ADULT

    asyncio.run(run())


def test_matrix_call_required_wake_word_wins_solo_and_when_someone_joins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    brain = RecordingBrain("Yes.")
    core = _matrix_core(monkeypatch, tmp_path, brain, wake_word="required", wake_phrases=["say so"])
    rina, kael = Speaker(RINA_ID, Tier.ADULT), Speaker(KAEL_ID, Tier.ADULT)
    core._stt = StubTranscriber(
        "turn on the office light",          # solo, no wake -> dropped
        "SaySo, what time is it",            # solo, joined wake -> admitted with turn_source=wake
        "background chatter",                # solo, follow-up window -> turn_source=followup (never skipped)
        "stop",                              # closes window
        "turn on the office light",          # joined, no wake -> dropped
    )  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([rina])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(rina)
            t.feed(rina.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)
            t.feed(rina.identity, _speech(1.0, ms=600))
            await waiter.wait_done(2)
            t.feed(rina.identity, _speech(1.0, ms=600))
            await waiter.wait_done(3)
            t.feed(rina.identity, _speech(1.0, ms=600))
            await waiter.wait_done(4)
            t._roster = [rina, kael]
            t.feed(rina.identity, _speech(1.0, ms=600))
            await waiter.wait_done(5)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert [(c["text"], c["kw"].get("turn_source")) for c in brain.calls] == [
        ("what time is it", "wake"),
        ("background chatter", "followup"),
    ]


def test_matrix_call_wake_word_off_answers_solo_and_when_someone_joins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    brain = RecordingBrain("Yes.")
    core = _matrix_core(monkeypatch, tmp_path, brain, wake_word="off")
    rina, kael = Speaker(RINA_ID, Tier.ADULT), Speaker(KAEL_ID, Tier.ADULT)
    core._stt = StubTranscriber("what time is it", "and the weather")  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([rina])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(rina)
            t.feed(rina.identity, _speech(1.0, ms=600))
            await waiter.wait_done(1)
            t._roster = [rina, kael]
            t.feed(rina.identity, _speech(1.0, ms=600))
            await waiter.wait_done(2)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert [c["text"] for c in brain.calls] == ["what time is it", "and the weather"]


def test_esphome_strips_configured_and_joined_wake_phrase_before_introduction(tmp_path: Path):
    brain = RecordingBrain("ok")
    core = _esp_session(tmp_path, brain, wake_phrases=["say so"]).core
    assert core._gate.admit("u1", "say so, meet Theo.", b"").text == "meet Theo."
    assert core._gate.admit("u2", "SaySo, meet Theo.", b"").text == "meet Theo."
    assert core._gate.admit("u3", "librarian, meet Theo.", b"").action == "drop"


def test_legacy_call_invite_only_answers_allowed_accounts_and_rooms_once_per_call():
    client = _FakeMatrixClient()
    w = Watcher(_lk_cfg(), parse_matrix({"matrix": {"homeserver_url": "https://m.example.test", "user_id": BOT_ID, "device_id": BOT_DEV, "rooms": [ROOM_ID]}}),
                client, lambda cfg, room="": None)  # type: ignore[arg-type]

    async def run() -> None:
        await w.handle_legacy_calls("!other:example.test", [{"type": "m.call.invite", "sender": RINA_ID, "content": {"call_id": "x"}}])
        await w.handle_legacy_calls(ROOM_ID, [{"type": "m.call.invite", "sender": "@stranger:example.test", "content": {"call_id": "x"}}])
        await w.handle_legacy_calls(ROOM_ID, [{"type": "m.call.invite", "sender": RINA_ID, "content": {"call_id": "c1"}}])
        await w.handle_legacy_calls(ROOM_ID, [{"type": "m.call.invite", "sender": RINA_ID, "content": {"call_id": "c1"}}])
        await w.handle_legacy_calls(ROOM_ID, [{"type": "m.call.invite", "sender": RINA_ID, "content": {"call_id": "c2"}}])

    asyncio.run(run())
    assert client.posted == [(ROOM_ID, LEGACY_CALL_NOTICE, False), (ROOM_ID, LEGACY_CALL_NOTICE, False)]


def test_matrix_sync_filter_requests_legacy_call_invites():
    seen: list[dict[str, Any]] = []

    class CapClient(MatrixClient):
        async def _call(self, what, method, url, *, auth=True, json=None, params=None, total_s=None):  # type: ignore[override]
            seen.append(params or {})
            return {"next_batch": "s1"}

    import json as _json

    c = CapClient("https://m.example.test", "tok", session=object())  # type: ignore[arg-type]
    asyncio.run(c.sync(None, 0, (ROOM_ID,)))
    flt = _json.loads(seen[0]["filter"])
    assert "m.call.invite" in flt["room"]["timeline"]["types"]


def test_debug_recording_dir_creation_and_check_report_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _lk_cfg()
    missing = tmp_path / "new-calls"
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(missing), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": RINA_ID}
    # check (create=False) allows missing dir (will be created 0700 on run)
    assert check_recording_dir(str(missing)) is None
    assert check_recording(env, cfg=cfg, create=False).enabled
    assert not missing.exists()
    # run (create=True) creates it with 0700
    assert check_recording(env, cfg=cfg, create=True).enabled
    assert stat.S_IMODE(missing.stat().st_mode) == 0o700
    # Existing 0755 dir fails both check_recording and recording_line, and is NOT silently chmodded
    open_dir = tmp_path / "open-calls"
    open_dir.mkdir(mode=0o755)
    os.chmod(open_dir, 0o755)
    open_env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(open_dir), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": RINA_ID}
    with pytest.raises(Exception, match="0755"):
        check_recording(open_env, cfg=cfg, create=True)
    assert stat.S_IMODE(open_dir.stat().st_mode) == 0o755
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(open_dir))
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", RINA_ID)
    assert recording_line(cfg=cfg).startswith("FAIL") and "0755" in recording_line(cfg=cfg)


def test_matrix_call_wake_unrecognized_counts_as_owner_but_followup_unalike_gets_unknown_rights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
):
    from onmysayso_client import people as people_mod
    from onmysayso_voice.speakerid.access import Cap

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path)
    brain = RecordingBrain("ok")
    brain.knows_voice_sessions = True  # type: ignore[attr-defined]  # match CoreBrain so c3 exercises the session path
    core = _matrix_core(monkeypatch, tmp_path, brain, people=_people_dict(profiles), wake_word="required")
    rina = Speaker(RINA_ID, Tier.ADULT)
    core._stt = StubTranscriber(
        "Librarian, what time is it",  # stranger voice, wake phrase -> counts as Rina (owner)
        "turn on the office light",    # stranger voice, follow-up no wake -> unknown + RESTRICTED
        "what time is it",             # Rina's own voice, follow-up -> recognized as Rina (adult)
        "turn on the office light",    # short TV/stranger voice (< judge_s, unalike session) -> unknown + RESTRICTED
    )  # type: ignore[assignment]

    async def run() -> None:
        t = RosterTransport([rina])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(rina)
            t.feed(rina.identity, _speech(VOICES["stranger"], ms=1500))
            await waiter.wait_done(1)
            t.feed(rina.identity, _speech(VOICES["stranger"], ms=1500))
            await waiter.wait_done(2)
            t.feed(rina.identity, _speech(VOICES["rina"], ms=1500))
            await waiter.wait_done(3)
            t.feed(rina.identity, _speech(VOICES["stranger"], ms=1500))
            await waiter.wait_done(4)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert len(brain.calls) == 4
    c0, c1, c2, c3 = brain.calls
    assert (c0["access"].person, c0["access"].profile) == (RINA_ID, "adult")
    assert (c1["access"].person, c1["access"].profile) == (SOMEONE_ACCT, "unknown")
    assert not c1["access"].allows(Cap.DEVICE_CONTROL)
    assert not c1["access"].allows(Cap.READ_PRIVATE_MEMORY)
    assert (c2["access"].person, c2["access"].profile) == (RINA_ACCT, "adult")
    assert (c3["access"].person, c3["access"].profile) == (SOMEONE_ACCT, "unknown")
    assert c3["kw"]["known_by"].how == "session"
    assert c3["kw"]["known_by"].nearest == ""
    assert not c3["access"].allows(Cap.DEVICE_CONTROL)
    assert not c3["access"].allows(Cap.READ_PRIVATE_MEMORY)


def test_matrix_call_open_introduction_hears_answer_without_wake_only_for_intro(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
):
    from onmysayso_client import people as people_mod

    monkeypatch.setattr(people_mod, "load_embedder", lambda _model: _embed)
    profiles = _make_profiles(tmp_path)
    brain = RecordingBrain("core answered")
    core = _matrix_core(
        monkeypatch, tmp_path, brain,
        people=_people_dict(profiles, newcomers={"theo": "acct-theo"}),
        wake_word="required",
    )
    kael = Speaker(KAEL_ID, Tier.ADULT)
    theo = Speaker(THEO_ID, Tier.RESTRICTED)
    core._stt = StubTranscriber(
        "Librarian, meet Theo.",                 # Kael opens the introduction
        "Yes.",                                  # Theo answers on own stream, no wake
        "off the record, turn on the light",     # private phrase: introduction returns None, must NOT reach core
        "Stop.",                                 # closes the introduction without wake
        "turn on the office light",              # after intro ends, dropped without wake
    )  # type: ignore[assignment]
    agreed_after_yes: list[bool] = []
    open_after_stop: list[bool] = []

    async def run() -> None:
        t = RosterTransport([kael, theo])

        async def script() -> None:
            waiter = _TurnWaiter(core)
            t.add_speaker(kael)
            t.add_speaker(theo)
            t.feed(kael.identity, _speech(VOICES["kael"], ms=1500))
            await waiter.wait_done(1)
            assert core._brain.meeting_open  # type: ignore[attr-defined]
            t.feed(theo.identity, _speech(VOICES["theo"], ms=1500))
            await waiter.wait_done(2)
            agreed_after_yes.append(bool(core._brain._meeting and core._brain._meeting.agreed))  # type: ignore[attr-defined]
            assert not core._gate.window_open(theo.identity)
            t.feed(theo.identity, _speech(VOICES["theo"], ms=1500))
            await waiter.wait_done(3)
            t.feed(theo.identity, _speech(VOICES["theo"], ms=1500))
            await waiter.wait_done(4)
            open_after_stop.append(bool(core._brain.meeting_open))  # type: ignore[attr-defined]
            t.feed(theo.identity, _speech(VOICES["theo"], ms=1500))
            await waiter.wait_done(5)

        await _drive_core(core, t, script)

    asyncio.run(run())
    assert agreed_after_yes == [True]
    assert open_after_stop == [False]
    assert brain.calls == []
    assert not core._gate.window_open(theo.identity)
