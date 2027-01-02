"""Satellite adapters driving the REAL ``Session`` classes and ``build_core`` (zero sockets).

- ``room_speaker``: real ``esphome_satellite.session.Session`` (only ``AudioServer``, ``Device``,
  STT, TTS, embedder, VAD, and ``CoreBrain`` replaced)
- ``computer``: real ``local_satellite.session.Session`` (only ``Backend``, wake spotter,
  STT, TTS, embedder, VAD, and ``CoreBrain`` replaced)
- ``matrix_call``: real ``livekit_agent.room_agent.build_core`` (only ``WyomingSTT``,
  ``WyomingTTS``, and ``CoreBrain`` replaced)
- ``matrix_chat``: real ``livekit_agent.matrix_text.TextChats`` + ``ParticipantDirectory``
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.policy import Role, Tier
from onmysayso_voice.transport import EnergyVad, Speaker, SpeakerStream
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, recording_banner
from onmysayso_voice.transport.segment import FRAME_BYTES
from onmysayso_voice.transport.types import Transport, TransportCapabilities

from evals.simhouse.clock import SimClock
from evals.simhouse.schema import PersonSpec, Scene
from evals.simhouse.speech import MistakeRecognizer, SimTts, VoiceBank

ROOT = Path(__file__).resolve().parents[2]
_ESP_TESTS = ROOT / "apps" / "esphome-satellite" / "tests"
if str(_ESP_TESTS) not in sys.path:
    sys.path.insert(0, str(_ESP_TESTS))

import esphome_satellite.config as esp_config  # noqa: E402
import esphome_satellite.session as esp_session  # noqa: E402
import livekit_agent.config as lk_config  # noqa: E402
import livekit_agent.room_agent as lk_room_agent  # noqa: E402
import local_satellite.config as local_config  # noqa: E402
import local_satellite.session as local_session  # noqa: E402
import onmysayso_client.people as sat_people  # noqa: E402
from esphome_satellite.transport import Phase  # noqa: E402
from livekit_agent.matrix_text import TextChats  # noqa: E402
from local_satellite.audio_io import BLOCK_MS, DeviceInfo  # noqa: E402
from espscenes import InMemoryAudioServer, SceneDevice  # type: ignore[import-not-found]  # noqa: E402

_PATCH_LOCK = threading.RLock()


async def _wait_until(pred: Callable[[], bool], timeout_s: float = 4.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if pred():
            return True
        await asyncio.sleep(0.01)
    return pred()


def _role_enum(role: str) -> Role:
    return {"adult": Role.ADULT, "teen": Role.TEEN, "child": Role.CHILD}.get(role, Role.CHILD)


def _tier_enum(role: str) -> Tier:
    return {
        "adult": Tier.ADULT,
        "teen": Tier.TEEN,
        "child": Tier.RESTRICTED,
        "guest": Tier.RESTRICTED,
    }.get(role, Tier.RESTRICTED)


def _setup_profiles(scene: Scene, tmp_path: Path, bank: VoiceBank) -> tuple[Path, dict[str, str], dict[str, str], tuple[str, ...]]:
    from onmysayso_voice.speakerid.policy import ProfileStore

    profiles_path = tmp_path / "voices.npz"
    store = ProfileStore()
    accounts: dict[str, str] = {}
    newcomers: dict[str, str] = {}
    children: list[str] = []
    for p in scene.people:
        if p.known:
            store.enroll(p.slug, _role_enum(p.role), [bank.vec(p.voice_id)])
            accounts[p.slug] = p.acct
        elif p.newcomer:
            newcomers[p.slug] = p.acct
            if p.role == "child":
                children.append(p.slug)
    store.save(profiles_path)
    return profiles_path, accounts, newcomers, tuple(children)


def _recording_env(scene: Scene, tmp_path: Path) -> tuple[dict[str, str], Path | None, bool, str]:
    rec_cfg = scene.settings.get("recording") or {}
    if not rec_cfg.get("enabled"):
        return {}, None, False, ""
    rec_dir = tmp_path / "recordings"
    account = str(rec_cfg.get("account", EVERYONE))
    env = {DIR_ENV: str(rec_dir), ACCOUNT_ENV: account}
    banner = recording_banner(True, env)
    return env, rec_dir, True, banner


def _people_dict(
    scene: Scene,
    profiles_path: Path,
    accounts: dict[str, str],
    newcomers: dict[str, str],
    children: tuple[str, ...],
    unknown_acct: str,
) -> dict[str, Any] | None:
    if scene.settings.get("use_people") is False or not accounts:
        return None
    d: dict[str, Any] = {
        "profiles": str(profiles_path),
        "model": "campplus",
        "accounts": dict(accounts),
        "unknown": unknown_acct,
        "threshold": 0.4,
        "margin": 0.05,
        "keep_s": 180.0,
        "still_learning": bool(scene.settings.get("still_learning", False)),
        "sensitivity": "balanced",
        "private_phrases": ["off the record", "private", "privately"],
    }
    if newcomers:
        d["newcomers"] = dict(newcomers)
    if children:
        d["children"] = list(children)
    return d


@contextlib.contextmanager
def _patch_embedder(embed: Any) -> Iterator[None]:
    with _PATCH_LOCK:
        orig = sat_people.load_embedder
        sat_people.load_embedder = lambda _model: embed  # type: ignore[assignment]
        try:
            yield
        finally:
            sat_people.load_embedder = orig


@contextlib.contextmanager
def _patch_esp_audio_server(server: InMemoryAudioServer) -> Iterator[None]:
    with _PATCH_LOCK:
        orig = esp_session.AudioServer
        esp_session.AudioServer = lambda _loudspeaker=None: server  # type: ignore[assignment]
        try:
            yield
        finally:
            esp_session.AudioServer = orig


@contextlib.contextmanager
def _patch_lk_dependencies(stt: Any, tts: Any, brain: Any) -> Iterator[None]:
    with _PATCH_LOCK:
        orig_stt = lk_room_agent.WyomingSTT
        orig_tts = lk_room_agent.WyomingTTS
        orig_brain = lk_room_agent.CoreBrain
        lk_room_agent.WyomingSTT = lambda *a, **k: stt  # type: ignore[assignment]
        lk_room_agent.WyomingTTS = lambda *a, **k: tts  # type: ignore[assignment]
        lk_room_agent.CoreBrain = lambda *a, **k: brain  # type: ignore[assignment]
        try:
            yield
        finally:
            lk_room_agent.WyomingSTT = orig_stt
            lk_room_agent.WyomingTTS = orig_tts
            lk_room_agent.CoreBrain = orig_brain


class _SafeSceneDevice(SceneDevice):
    """``SceneDevice`` that safely ignores wake attempts when already streaming (no crash)."""

    async def wake(self, phrase: str | None = "Okay Nabu") -> None:
        if self.state != "IDLE":
            return
        await super().wake(phrase)


class _SimSpotter:
    """Wake spotter for ``local_satellite.session.Session`` triggered on explicit wake or loud audio."""

    def __init__(self) -> None:
        self.heard = "LIBRARIAN"
        self.resets = 0
        self._trigger = False

    def trigger(self, phrase: str = "LIBRARIAN") -> None:
        self.heard = phrase
        self._trigger = True

    def feed(self, x: np.ndarray) -> bool:
        if self._trigger:
            rms = float(np.sqrt((x ** 2).mean())) if len(x) else 0.0
            if rms > 0.03:
                self._trigger = False
                return True
        return False

    def reset(self) -> None:
        self.resets += 1


class _SimStream:
    latency_s = 0.01

    def __init__(self, room: _SimAudioRoom, name: str, tick: Callable[[], None], *, speed: float = 5.0) -> None:
        self._room, self._name, self._tick = room, name, tick
        self._step_s = (BLOCK_MS / 1000.0) / max(1.0, speed)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        due = time.monotonic()
        while not self._stop.is_set() and self._name in self._room.plugged:
            self._tick()
            due += self._step_s
            wait_s = due - time.monotonic()
            if wait_s > 0:
                time.sleep(wait_s)
            elif wait_s < -0.05:
                due = time.monotonic()

    @property
    def active(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1.0)


class _SimAudioRoom:
    """In-memory ``local_satellite.audio_io.Backend`` (16 kHz mic, 24 kHz speaker, zero devices)."""

    def __init__(self, *, mic_rate: int = 16000, speaker_rate: int = 24000) -> None:
        self.rates = {"Desk Mic": mic_rate, "Desk Speaker": speaker_rate}
        self.plugged = {"Desk Mic", "Desk Speaker"}
        self.order = ["Desk Mic", "Desk Speaker"]
        self._lock = threading.Lock()
        self._said = np.zeros(0, dtype=np.float32)
        self.played_bytes = 0
        self.play_count = 0

    def devices(self) -> list[DeviceInfo]:
        return [
            DeviceInfo(i, n, int("Mic" in n), 2 * int("Speaker" in n), self.rates[n])
            for i, n in enumerate(self.order)
            if n in self.plugged
        ]

    def speak(self, pcm16k: bytes) -> None:
        arr = np.frombuffer(pcm16k, "<i2").astype(np.float32) / 32768.0
        with self._lock:
            self._said = np.concatenate([self._said, arr])

    @property
    def said_all(self) -> bool:
        with self._lock:
            return len(self._said) == 0

    def open_input(self, dev: DeviceInfo, on_audio: Callable[[bytes], None]) -> _SimStream:
        n = dev.rate * BLOCK_MS // 1000

        def tick() -> None:
            with self._lock:
                x = np.zeros(n, dtype=np.float32)
                take = min(n, len(self._said))
                if take:
                    x[:take] = self._said[:take]
                    self._said = self._said[take:]
            on_audio((np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes())

        return _SimStream(self, dev.name, tick)

    def open_output(self, dev: DeviceInfo, fill: Callable[[int], bytes]) -> _SimStream:
        n = dev.rate * BLOCK_MS // 1000

        def tick() -> None:
            raw = fill(n)
            x = np.frombuffer(raw, "<i2")
            if len(x) and int(np.abs(x).max()) > 200:
                self.played_bytes += len(raw)
                self.play_count += 1

        return _SimStream(self, dev.name, tick)


class _InProcessCallTransport(Transport):
    """In-process LiveKit-like multi-participant ``Transport`` fed into real ``room_agent.build_core``."""

    def __init__(self, speakers: list[Speaker]) -> None:
        self.speakers = list(speakers)
        self.speaker = speakers[0]
        self._new: asyncio.Queue[SpeakerStream | None] = asyncio.Queue()
        self._mics: dict[str, asyncio.Queue[bytes | None]] = {s.identity: asyncio.Queue() for s in speakers}
        self._over = asyncio.Event()
        self.played: list[tuple[bytes, int]] = []
        self.recorder: Any = None
        self.stops = 0

    def capabilities(self) -> TransportCapabilities:
        return TransportCapabilities(knows_listeners=True)  # as ``LiveKitTransport``

    async def join(self) -> None:
        for s in self.speakers:
            self._new.put_nowait(SpeakerStream(s, self._iter_mic(s.identity)))

    async def _iter_mic(self, identity: str) -> AsyncIterator[bytes]:
        q = self._mics[identity]
        while (chunk := await q.get()) is not None:
            yield chunk

    async def leave(self) -> None:
        self.hang_up()

    def hang_up(self) -> None:
        if not self._over.is_set():
            self._over.set()
            for q in self._mics.values():
                q.put_nowait(None)
            self._new.put_nowait(None)

    async def streams(self) -> AsyncIterator[SpeakerStream]:
        while (s := await self._new.get()) is not None:
            yield s

    async def roster(self) -> list[Speaker | None] | None:
        return list(self.speakers)

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        self.played.append((pcm, sample_rate))

    async def drain(self) -> None:
        await asyncio.sleep(0.01)

    async def stop(self) -> None:
        self.stops += 1

    async def feed_pcm(self, identity: str, pcm: bytes) -> None:
        q = self._mics.get(identity)
        if q is None:
            return
        for i in range(0, len(pcm), FRAME_BYTES):
            frame = pcm[i : i + FRAME_BYTES]
            if len(frame) < FRAME_BYTES:
                frame = frame + bytes(FRAME_BYTES - len(frame))
            q.put_nowait(frame)
        silence = bytes(FRAME_BYTES)
        for _ in range(30):
            q.put_nowait(silence)
        await asyncio.sleep(0.01)


class _InMemoryMatrixClient:
    def __init__(self, room_id: str, bot_id: str, people: tuple[PersonSpec, ...]) -> None:
        self.room_id = room_id
        self.bot_id = bot_id
        self.members = [bot_id, *(p.acct for p in people if p.known)]
        self.posted: list[tuple[str, str]] = []

    async def room_state(self, room_id: str) -> list[dict[str, Any]]:
        del room_id
        return [{"type": "m.room.member", "state_key": u, "content": {"membership": "join"}} for u in self.members]

    async def send_notice(self, room_id: str, text: str, *, notify: bool = False) -> None:
        del notify
        self.posted.append((room_id, text))


class _ChatBrainAdapter:
    """Thin adapter presenting a sim bridge with ``CoreBrain``'s ``reply(text, history, access)``."""

    def __init__(self, bridge: Any) -> None:
        self._bridge = bridge

    def set_notify_sink(self, sink: Any) -> None:
        self._bridge.set_notify_sink(sink)

    async def reply(self, text: str, history: list[dict[str, str]], access: Any) -> str:
        return await self._bridge.reply(text, history, access)

    async def close(self) -> None:
        return None


def _hold_brain_reply(core: Any, bridge: Any, clock: SimClock) -> None:
    """Match core_ws.SimCoreBridge.reply: hold SimClock while Introductions runs sub-ms embed work via to_thread,
    so the 2 s wait-sign timer on SimClock does not jump ahead before the core replies."""
    if core._brain is bridge:
        return
    orig_brain_reply = core._brain.reply

    async def _held_brain_reply(*args: Any, **kwargs: Any) -> Any:
        with clock.hold():
            return await orig_brain_reply(*args, **kwargs)

    core._brain.reply = _held_brain_reply


async def run_on_room_speaker(
    scene: Scene,
    tmp_path: Path,
    bridge: Any,
    embed: Any,
    stt: MistakeRecognizer,
    tts: SimTts,
    profiles_path: Path,
    accounts: dict[str, str],
    newcomers: dict[str, str],
    children: tuple[str, ...],
    unknown_acct: str,
    clock: SimClock,
    execute_lines: Callable[..., Any],
) -> tuple[Path | None, bool, str, list[str], list[str], int, list[float | None]]:
    """Run ``scene`` through the REAL ``esphome_satellite.session.Session``."""
    room_kind = str(scene.settings.get("room_kind", "shared"))
    barge_in = bool(scene.settings.get("barge_in", False))
    listen_s = float(scene.settings.get("listen_s", 0.6))
    conv_max_s = float(scene.settings.get("conversation_max_s", 300.0))
    unfinished_wait_s = float(scene.settings.get("unfinished_wait_s", 0.8))
    first_acct = next(iter(accounts.values()), unknown_acct)
    rec_env, rec_dir, rec_on, rec_banner = _recording_env(scene, tmp_path)
    rec_cfg = scene.settings.get("recording") or {}

    raw_cfg: dict[str, Any] = {
        "device": {"host": "127.0.0.1", "wake_word": "okay_nabu"},
        "room": {"name": scene.room, "kind": room_kind, "account": first_acct},
        "core": {"url": "ws://127.0.0.1:9/ws", "device_id": "sim-room_speaker", "token_env": "SIM_TOKEN"},
        "stt": {"host": "127.0.0.1", "port": 10300},
        "tts": {"host": "127.0.0.1", "port": 10210, "sample_rate": tts.sample_rate},
        "listening": {
            "phrases": [str(w) for w in scene.settings.get("wake_phrases", ("librarian", "hey librarian"))],
            "listen_s": listen_s,
            "conversation_max_s": conv_max_s,
            "unfinished_wait_s": unfinished_wait_s,
            "barge_in": barge_in,
            "barge_in_min_words": int(scene.settings.get("barge_in_min_words", 1 if barge_in else 0)),
        },
    }
    if rec_on:
        raw_cfg["recording"] = {
            "consent": bool(rec_cfg.get("consent", True)),
            "dir": str(rec_dir),
            "account": str(rec_cfg.get("account", EVERYONE)),
        }
    people_tbl = _people_dict(scene, profiles_path, accounts, newcomers, children, unknown_acct)
    if people_tbl is not None:
        raw_cfg["people"] = people_tbl
    wp_cfg = scene.settings.get("while_playing") or {}
    if wp_cfg:
        raw_cfg["while_playing"] = {
            "sources": list(wp_cfg.get("sources") or ()),
            "behavior": str(wp_cfg.get("behavior", "careful")),
            "linger_s": float(wp_cfg.get("linger_s", 0.5)),
        }

    cfg = esp_config.parse_config(raw_cfg)
    server = InMemoryAudioServer()
    dev = _SafeSceneDevice(server, speed=40.0, wake_words=["okay_nabu"])

    with _patch_esp_audio_server(server), _patch_embedder(embed):
        session = esp_session.Session(
            cfg,
            environ={**rec_env, "SIM_TOKEN": "sim-fake"},
            stt=stt,
            tts=tts,
            brain=bridge,
            vad_factory=EnergyVad,
            stand_in=dev,
            clock=clock,
        )

    for p in scene.people:
        if p.known or p.newcomer:
            await bridge.ensure_connected(p.acct)
    await bridge.ensure_connected(unknown_acct)

    turns_ended = 0
    orig_ev = session._event

    def tracked_ev(event: str, detail: str) -> None:
        nonlocal turns_ended
        if event == "turn" and detail != "start":
            turns_ended += 1
        orig_ev(event, detail)

    session.core._on_event = tracked_ev  # type: ignore[attr-defined]
    session.core._clock = clock  # type: ignore[attr-defined]
    session.core._sleep = clock.sleep  # type: ignore[attr-defined]
    _hold_brain_reply(session.core, bridge, clock)
    session.transport._gate._clock = clock  # type: ignore[attr-defined]
    task = asyncio.create_task(session.run())
    tv_replies: list[str] = []
    notes: list[str] = []
    line_sound_lats: list[float | None] = []
    reply_wait_s = max(4.5, float(scene.settings.get("llm_delay_s", 0.0)) * 2.5 + float(scene.settings.get("stt_delay_s", 0.0)) + 2.0)
    try:
        await _wait_until(lambda: session.transport.problem is None, 4.0)

        async def speak_fn(voice_id: str, pcm: bytes, wake: bool | str | None, is_tv: bool, over_answer: bool) -> None:
            del voice_id
            if is_tv:
                session.playback.heard(True)
                await session.transport.follow_playback()
                before = len(tts.said)
                await dev.wake("Okay Nabu")
                if dev.state == "STREAMING_MICROPHONE":
                    await dev.say(pcm)
                await _wait_until(lambda: len(tts.said) > before, 0.8)
                if len(tts.said) > before:
                    tv_replies.extend(tts.said[before:])
                return
            if over_answer:
                await _wait_until(lambda: session.transport.phase is Phase.SPEAKING, 0.6)
                await session.core.interrupt()
            before = len(tts.said)
            before_chunk = len(tts.first_chunk_at)
            done_before = turns_ended
            if wake is not False and wake is not None:
                phrase = "Okay Nabu" if wake is True else str(wake)
                await dev.wake(phrase)
            elif wake is None:
                await dev.button()
            if wake is not False and dev.state != "STREAMING_MICROPHONE":
                notes.append("wake refused while playing")
                line_sound_lats.append(None)
                return
            end_of_speech = clock()
            wall_t0 = time.monotonic()
            await dev.say(pcm)
            audio_wall_s = time.monotonic() - wall_t0
            await _wait_until(lambda: turns_ended > done_before or len(tts.said) > before, reply_wait_s)
            if len(tts.first_chunk_at) > before_chunk:
                sim_lat = max(0.0, tts.first_chunk_at[-1] - end_of_speech)
                wall_lat = max(0.0, tts.wall_first_chunk_at[-1] - wall_t0 - audio_wall_s)
                line_sound_lats.append(max(sim_lat, wall_lat))
            else:
                line_sound_lats.append(None)

        def tv_toggle(on: bool) -> None:
            session.playback.heard(on)
            asyncio.create_task(session.transport.follow_playback())  # noqa: RUF006

        await execute_lines(
            speak_fn=speak_fn,
            tv_toggle=tv_toggle,
            wait_idle=lambda s: _wait_until(lambda: session.transport.phase is Phase.IDLE, s),
            wait_listening=lambda s: _wait_until(lambda: session.transport.phase is Phase.LISTENING, s),
            guard_s=0.0,
        )
        await asyncio.sleep(0.08)
    finally:
        session.quit()
        await asyncio.wait_for(task, 5.0)
    sound_count = len(tts.said)
    return rec_dir, rec_on, rec_banner, tv_replies, notes, sound_count, line_sound_lats


async def run_on_computer(
    scene: Scene,
    tmp_path: Path,
    bridge: Any,
    embed: Any,
    stt: MistakeRecognizer,
    tts: SimTts,
    profiles_path: Path,
    accounts: dict[str, str],
    newcomers: dict[str, str],
    children: tuple[str, ...],
    unknown_acct: str,
    clock: SimClock,
    execute_lines: Callable[..., Any],
) -> tuple[Path | None, bool, str, list[str], list[str], int, list[float | None]]:
    """Run ``scene`` through the REAL ``local_satellite.session.Session``."""
    room_kind = str(scene.settings.get("room_kind", "shared"))
    barge_in = bool(scene.settings.get("barge_in", False))
    wake_phrases = [str(w) for w in scene.settings.get("wake_phrases", ("librarian", "hey librarian"))]
    idle_s = float(scene.settings.get("idle_s", 20.0))
    conv_max_s = float(scene.settings.get("conversation_max_s", 300.0))
    unfinished_wait_s = float(scene.settings.get("unfinished_wait_s", 0.8))
    first_acct = next(iter(accounts.values()), unknown_acct)
    rec_env, rec_dir, rec_on, rec_banner = _recording_env(scene, tmp_path)
    rec_cfg = scene.settings.get("recording") or {}

    raw_cfg: dict[str, Any] = {
        "device": {"input": "Desk Mic", "output": "Desk Speaker"},
        "room": {"name": scene.room, "kind": room_kind, "account": first_acct},
        "core": {"url": "ws://127.0.0.1:9/ws", "device_id": "sim-computer", "token_env": "SIM_TOKEN"},
        "stt": {"host": "127.0.0.1", "port": 10300},
        "tts": {"host": "127.0.0.1", "port": 10210, "sample_rate": tts.sample_rate},
        "listening": {
            "wake": "acoustic",
            "trust_wake_model": bool(scene.settings.get("trust_wake_model", False)),
            "phrases": wake_phrases,
            "idle_s": idle_s,
            "conversation_max_s": conv_max_s,
            "unfinished_wait_s": unfinished_wait_s,
            "tone": False,
        },
        "echo": {
            "mode": "device" if barge_in else "mute",
            "barge_in_min_words": int(scene.settings.get("barge_in_min_words", 1 if barge_in else 0)),
            "barge_in_voice_ms": 0,
            "guard_ms": int(float(scene.settings.get("echo_guard_s", 0.0)) * 1000),
        },
    }
    if rec_on:
        raw_cfg["recording"] = {
            "consent": bool(rec_cfg.get("consent", True)),
            "dir": str(rec_dir),
            "account": str(rec_cfg.get("account", EVERYONE)),
        }
    people_tbl = _people_dict(scene, profiles_path, accounts, newcomers, children, unknown_acct)
    if people_tbl is not None:
        raw_cfg["people"] = people_tbl

    cfg = local_config.parse_config(raw_cfg)
    room = _SimAudioRoom()
    spotter = _SimSpotter()

    with _patch_embedder(embed):
        session = local_session.Session(
            cfg,
            room,
            environ={**rec_env, "SIM_TOKEN": "sim-fake"},
            spotter=spotter,
            stt=stt,
            tts=tts,
            brain=bridge,
            vad_factory=EnergyVad,
            retry_s=0.05,
            clock=clock,
        )

    for p in scene.people:
        if p.known or p.newcomer:
            await bridge.ensure_connected(p.acct)
    await bridge.ensure_connected(unknown_acct)

    turns_ended = 0
    orig_ev = session._event

    def tracked_ev(event: str, detail: str) -> None:
        nonlocal turns_ended
        if event == "turn" and detail != "start":
            turns_ended += 1
        orig_ev(event, detail)

    session.core._on_event = tracked_ev  # type: ignore[attr-defined]
    session.core._clock = clock  # type: ignore[attr-defined]
    session.core._sleep = clock.sleep  # type: ignore[attr-defined]
    _hold_brain_reply(session.core, bridge, clock)
    session.wake_gate._clock = clock  # type: ignore[attr-defined]
    task = asyncio.create_task(session.run())
    tv_replies: list[str] = []
    notes: list[str] = []
    line_sound_lats: list[float | None] = []
    reply_wait_s = max(4.5, float(scene.settings.get("llm_delay_s", 0.0)) * 2.5 + float(scene.settings.get("stt_delay_s", 0.0)) + 2.5)
    try:
        await _wait_until(lambda: session.transport.audio.up or task.done(), 4.0)

        async def speak_fn(voice_id: str, pcm: bytes, wake: bool | str | None, is_tv: bool, over_answer: bool) -> None:
            del voice_id
            if over_answer:
                await _wait_until(lambda: session._playing, 0.6)
                await session.interrupt()
            if wake is not False and not is_tv:
                phrase = wake_phrases[0] if wake in (True, None) else str(wake)
                spotter.trigger(phrase.upper())
            before = len(tts.said)
            before_chunk = len(tts.first_chunk_at)
            done_before = turns_ended
            # Capture virtual clock before feeding so STT/LLM/TTS advances are all measured.
            end_of_speech = clock()
            wall_t0 = time.monotonic()
            # Append trailing silence so EnergyVad ends the utterance cleanly.
            room.speak(pcm + bytes(16000 * 2))
            await _wait_until(lambda: room.said_all, max(3.0, len(pcm) / 32000.0 + 2.0))
            audio_wall_s = time.monotonic() - wall_t0
            await _wait_until(lambda: turns_ended > done_before or len(tts.said) > before, reply_wait_s)
            if is_tv and len(tts.said) > before:
                tv_replies.extend(tts.said[before:])
            if not is_tv:
                if len(tts.first_chunk_at) > before_chunk:
                    sim_lat = max(0.0, tts.first_chunk_at[-1] - end_of_speech)
                    wall_lat = max(0.0, tts.wall_first_chunk_at[-1] - wall_t0 - audio_wall_s)
                    line_sound_lats.append(max(sim_lat, wall_lat))
                else:
                    line_sound_lats.append(None)

        await execute_lines(
            speak_fn=speak_fn,
            tv_toggle=lambda _on: None,
            wait_idle=lambda _s: asyncio.sleep(max(0.08, cfg.guard_s + 0.2)),
            wait_listening=lambda _s: asyncio.sleep(max(0.08, cfg.guard_s + 0.2)),
            guard_s=cfg.guard_s,
        )
        await asyncio.sleep(0.1)
    finally:
        session.quit()
        await asyncio.wait_for(task, 5.0)
    return rec_dir, rec_on, rec_banner, tv_replies, notes, room.play_count or len(tts.said), line_sound_lats


async def run_on_matrix_call(
    scene: Scene,
    tmp_path: Path,
    bridge: Any,
    embed: Any,
    stt: MistakeRecognizer,
    tts: SimTts,
    profiles_path: Path,
    accounts: dict[str, str],
    newcomers: dict[str, str],
    children: tuple[str, ...],
    unknown_acct: str,
    clock: SimClock,
    execute_lines: Callable[..., Any],
) -> tuple[Path | None, bool, str, list[str], list[str], int, list[float | None]]:
    """Run ``scene`` through the REAL ``livekit_agent.room_agent.build_core``."""
    wake_phrases = [str(w) for w in scene.settings.get("wake_phrases", ("librarian", "hey librarian"))]
    # Respect room_agent's real default (lk_config.DEFAULT_WAKE_WORD) unless scene explicitly sets it.
    wake_word = str(scene.settings.get("wake_word", lk_config.DEFAULT_WAKE_WORD))
    barge_in = bool(scene.settings.get("barge_in", False))
    rec_env, rec_dir, rec_on, rec_banner = _recording_env(scene, tmp_path)

    adults = [p.acct for p in scene.people if p.known and p.role == "adult"]
    teens = [p.acct for p in scene.people if p.known and p.role == "teen"]
    children_accts = [p.acct for p in scene.people if p.known and p.role == "child"]

    raw_cfg: dict[str, Any] = {
        "livekit": {"url": "ws://127.0.0.1:7880"},
        "rooms": {"names": [scene.room]},
        "e2ee": {"default": False},
        "stt": {"host": "127.0.0.1", "port": 10300},
        "tts": {"host": "127.0.0.1", "port": 10210, "sample_rate": tts.sample_rate},
        "llm": {"base_url": "http://127.0.0.1:11500/v1", "model": "sim-fake"},
        "agent": {
            "engine": "core",
            "brain": "core",
            "barge_in": barge_in,
            "barge_in_min_words": int(scene.settings.get("barge_in_min_words", 1 if barge_in else 0)),
            "barge_in_voice_ms": 0,
            "echo_guard_ms": int(float(scene.settings.get("echo_guard_s", 0.3)) * 1000),
            "wake_word": wake_word,
            "wake_phrases": wake_phrases,
            "wake_idle_s": float(scene.settings.get("idle_s", 20.0)),
        },
        "core": {"url": "ws://127.0.0.1:9/ws", "device_id": "sim-matrix_call", "token_env": "SIM_TOKEN"},
        "participants": {
            "adults": adults,
            "teens": teens,
            "children": children_accts,
        },
    }
    people_tbl = _people_dict(scene, profiles_path, accounts, newcomers, children, unknown_acct)
    if people_tbl is not None:
        raw_cfg["people"] = people_tbl
    env: Mapping[str, str] = {**rec_env, "SIM_TOKEN": "sim-fake"}
    cfg = lk_config.parse_config(raw_cfg, environ=env)

    with _patch_lk_dependencies(stt, tts, bridge), _patch_embedder(embed):
        core = lk_room_agent.build_core(cfg, environ=env, room=scene.room, clock=clock)
    _hold_brain_reply(core, bridge, clock)
    # Replace core's default VAD with EnergyVad (no Silero model needed in fast mode).
    core._vad_factory = EnergyVad  # type: ignore[attr-defined]
    core._clock = clock  # type: ignore[attr-defined]
    core._sleep = clock.sleep  # type: ignore[attr-defined]
    core._gate._clock = clock  # type: ignore[attr-defined]

    speakers = [
        Speaker(p.acct, _tier_enum(p.role) if p.known else Tier.RESTRICTED)
        for p in scene.people
    ] or [Speaker(unknown_acct, Tier.RESTRICTED)]
    transport = _InProcessCallTransport(speakers)

    turns_ended = 0

    def on_ev(event: str, detail: str) -> None:
        nonlocal turns_ended
        if event == "turn" and detail != "start":
            turns_ended += 1

    core._on_event = on_ev  # type: ignore[attr-defined]

    for p in scene.people:
        if p.known or p.newcomer:
            await bridge.ensure_connected(p.acct)
    await bridge.ensure_connected(unknown_acct)

    rings_said = 0
    announce_once = core._announce_once

    async def counted_announce(*args: Any, **kwargs: Any) -> None:
        nonlocal rings_said
        await announce_once(*args, **kwargs)
        rings_said += 1

    core._announce_once = counted_announce  # type: ignore[method-assign]

    task = asyncio.create_task(core.run(transport))  # type: ignore[arg-type]
    tv_replies: list[str] = []
    notes: list[str] = []
    line_sound_lats: list[float | None] = []
    reply_wait_s = max(4.5, float(scene.settings.get("llm_delay_s", 0.0)) * 2.5 + float(scene.settings.get("stt_delay_s", 0.0)) + 2.0)
    try:
        async def speak_fn(voice_id: str, pcm: bytes, wake: bool | str | None, is_tv: bool, over_answer: bool) -> None:
            del wake, over_answer
            person = next((p for p in scene.people if p.voice_id == voice_id or p.slug == voice_id), None)
            target = person.acct if person and any(s.identity == person.acct for s in speakers) else speakers[0].identity
            before = len(tts.said)
            before_chunk = len(tts.first_chunk_at)
            done_before = turns_ended
            end_of_speech = clock()
            wall_t0 = time.monotonic()
            await transport.feed_pcm(target, pcm)
            audio_wall_s = time.monotonic() - wall_t0
            await _wait_until(lambda: turns_ended > done_before or len(tts.said) > before, reply_wait_s)
            if is_tv and len(tts.said) > before:
                tv_replies.extend(tts.said[before:])
            if not is_tv:
                if len(tts.first_chunk_at) > before_chunk:
                    sim_lat = max(0.0, tts.first_chunk_at[-1] - end_of_speech)
                    wall_lat = max(0.0, tts.wall_first_chunk_at[-1] - wall_t0 - audio_wall_s)
                    line_sound_lats.append(max(sim_lat, wall_lat))
                else:
                    line_sound_lats.append(None)

        await execute_lines(
            speak_fn=speak_fn,
            tv_toggle=lambda _on: None,
            wait_idle=lambda _s: asyncio.sleep(max(0.08, cfg.echo_guard_s + 0.2)),
            wait_listening=lambda _s: asyncio.sleep(max(0.08, cfg.echo_guard_s + 0.2)),
            announced=lambda: rings_said,
            guard_s=cfg.echo_guard_s,
        )
        await asyncio.sleep(0.08)
    finally:
        transport.hang_up()
        await asyncio.wait_for(task, 5.0)
    return rec_dir, rec_on, rec_banner, tv_replies, notes, len(transport.played), line_sound_lats


async def run_on_matrix_chat(
    scene: Scene,
    bridge: Any,
    clock: SimClock,
    execute_lines: Callable[..., Any],
) -> tuple[Path | None, bool, str, list[str], list[str], int, list[float | None]]:
    """Drives the real ``livekit_agent.matrix_text.TextChats`` over an in-memory Matrix client."""
    bot_id = "@librarian:example.org"
    room_id = f"!{scene.room}:example.org"
    client = _InMemoryMatrixClient(room_id, bot_id, scene.people)
    members = {p.acct: (p.slug, _role_enum(p.role)) for p in scene.people if p.known}
    directory = ParticipantDirectory(members)
    chats = TextChats(client, bot_id, directory, lambda _room: _ChatBrainAdapter(bridge))  # type: ignore[arg-type]
    seq = 0
    tv_replies: list[str] = []
    notes: list[str] = []
    line_sound_lats: list[float | None] = []
    reply_wait_s = max(0.25, float(scene.settings.get("llm_delay_s", 0.0)) * 2.5 + 1.5)
    try:
        async def speak_fn(who_slug: str, text: str, is_tv: bool) -> None:
            nonlocal seq
            if is_tv:
                notes.append("tv audio ignored by typed chat")
                return
            seq += 1
            person = next((p for p in scene.people if p.slug == who_slug or p.voice_id == who_slug), None)
            sender = person.acct if person else f"@{who_slug}:example.org"
            event = {
                "type": "m.room.message",
                "sender": sender,
                "event_id": f"$ev{seq}",
                "origin_server_ts": int((time.time() + 1) * 1000),
                "content": {"msgtype": "m.text", "body": text},
            }
            before = len(client.posted)
            sent_at = clock()
            chats.heard(room_id, [event])
            await _wait_until(lambda: len(client.posted) > before, reply_wait_s)
            if len(client.posted) > before:
                line_sound_lats.append(max(0.0, clock() - sent_at))
            else:
                line_sound_lats.append(None)

        await execute_lines(
            speak_fn=speak_fn,
            tv_toggle=lambda _on: None,
            wait_idle=lambda _s: asyncio.sleep(0.05),
            wait_listening=lambda _s: asyncio.sleep(0.05),
        )
        await asyncio.sleep(0.1)
    finally:
        await chats.close()
    rec_cfg = scene.settings.get("recording") or {}
    return None, bool(rec_cfg.get("enabled")), "", tv_replies, notes, len(client.posted), line_sound_lats


__all__ = [
    "run_on_computer",
    "run_on_matrix_call",
    "run_on_matrix_chat",
    "run_on_room_speaker",
    "_setup_profiles",
    "_InMemoryMatrixClient",
]
