"""Config checks, playing flag, and full satellite-session-to-HA scenes."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import numpy as np
import pytest
from esphome_satellite import __main__ as cli
from esphome_satellite import session as sat_session
from esphome_satellite.session import Session
from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.people import _maker
from onmysayso_client.settings import CoreConfig
from onmysayso_memory.memory import Event, Viewer
from onmysayso_protocol import messages as m
from onmysayso_tools.ha import OFFICE_LIGHT, Device, HaClient, HaError
from onmysayso_tools.home import HOME_TOOL, HomeTool
from onmysayso_tools.media import MediaConfig, MediaTool
from onmysayso_voice.speakerid.access import Cap, DeviceProfile, TurnAccess
from onmysayso_voice.speakerid.picker import KnownBy, SavedVoices
from onmysayso_voice.speakerid.policy import ProfileStore, Role
from onmysayso_voice.transport import EnergyVad
from web_client import server as ws_server

# The whole chain, from the satellite to Home Assistant: more than one app, so it lives here and not with the satellite.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "core-py"), str(REPO_ROOT / "apps/esphome-satellite/tests")]

from espfakes import FakeDevice, Stt, Tts, config, until  # noqa: E402
from household.brain import HouseholdBrain  # noqa: E402
from household.config import parse_config as parse_household_config  # noqa: E402
from test_scenes import (  # noqa: E402
    MAYA,
    UNKNOWN,
    InMemoryAudioServer,
    SceneDevice,
    SceneEmbedder,
    utterance_pcm as voice_pcm,
)


def in_a_loop(test):
    """These tests are coroutines, and the root run has no asyncio plugin."""
    @functools.wraps(test)
    def run(*args, **kwargs):
        asyncio.run(test(*args, **kwargs))
    return run


class _FakeWs:
    def __init__(self, sent: list[dict[str, Any]], acct: str) -> None:
        self.sent = sent
        self.closed = False
        self._acct = acct
        self._incoming: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self._incoming.put_nowait(aiohttp.WSMessage(
            aiohttp.WSMsgType.TEXT,
            json.dumps({
                "type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal",
                "guest": True, "child": False, "limits": {"max_text_frame_bytes": 16384},
                "features": ["speaker_attestation"],
            }),
            None,
        ))
        self._response = SimpleNamespace(
            history=[],
            connection=SimpleNamespace(transport=SimpleNamespace(get_extra_info=lambda k: ("127.0.0.1", 18765) if k == "peername" else None)),
        )

    async def send_str(self, data: str) -> None:
        msg = json.loads(data)
        self.sent.append(msg)
        if msg["type"] == "speaker.identify":
            self._incoming.put_nowait(aiohttp.WSMessage(
                aiohttp.WSMsgType.TEXT,
                json.dumps({"type": "speaker.state", "account": self._acct, "state": "identified", "reason": "identified"}),
                None,
            ))
        elif msg["type"] == "turn.start":
            tid = msg["turn_id"]
            self._incoming.put_nowait(aiohttp.WSMessage(
                aiohttp.WSMsgType.TEXT,
                json.dumps({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "ok"}),
                None,
            ))
            self._incoming.put_nowait(aiohttp.WSMessage(
                aiohttp.WSMsgType.TEXT,
                json.dumps({"type": "reply.done", "turn_id": tid, "reason": "complete"}),
                None,
            ))

    async def receive(self) -> aiohttp.WSMessage:
        return await self._incoming.get()

    async def close(self) -> None:
        self.closed = True


class _FakeSession:
    def __init__(self, sent: list[dict[str, Any]], acct: str) -> None:
        self.sent = sent
        self.acct = acct
        self.closed = False
        self.trust_env = False
        self._default_proxy = None

    async def ws_connect(self, *_a: Any, **_kw: Any) -> _FakeWs:
        return _FakeWs(self.sent, self.acct)

    async def close(self) -> None:
        self.closed = True


class _FakeHa:
    dry_run = False

    def __init__(self) -> None:
        self.converse_calls: list[str] = []
        self.media_calls: list[tuple[str, str]] = []
        self.states: dict[str, dict[str, Any]] = {
            "media_player.den": {"entity_id": "media_player.den", "state": "idle", "attributes": {"volume_level": 0.4}},
        }

    def exposed_devices(self, limit: int = 150) -> list[Device]:
        return [
            Device("Den Light", "light", "light.den"),
            Device("Bedroom Light", "light", "light.bedroom"),
            Device("Office Spots", "light", OFFICE_LIGHT),
        ][:limit]

    def restricted_names(self) -> list[tuple[str, str]]:
        return []

    def converse(self, request: str) -> dict[str, Any]:
        self.converse_calls.append(request)
        return {"ok": True, "changed": True, "speech": f"Done: {request}", "code": "", "targets": [], "failed": []}

    def office_light_id(self) -> str:
        return OFFICE_LIGHT

    def state(self, entity_id: str) -> dict[str, Any]:
        return self.states.get(entity_id, {"entity_id": entity_id, "state": "off", "attributes": {}})

    def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        self.media_calls.append((service, entity_id))
        if service == "media_player/media_stop":
            self.states[entity_id] = {"entity_id": entity_id, "state": "idle", "attributes": {"volume_level": 0.4}}
        return {"ok": True}


class _ScriptedLlm:
    name = "fake-local"
    base_url = "http://127.0.0.1:1"
    model = "fake"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, trace: Any = None):
        names = [t["function"]["name"] for t in tools]
        if any(msg.get("role") == "tool" for msg in messages):
            last = next(msg["content"] for msg in reversed(messages) if msg.get("role") == "tool")
            yield ("text", f"Done: {last}")
            return
        user = next((msg["content"] for msg in reversed(messages) if msg.get("role") == "user"), "")
        low = user.lower()
        if "forget" in low and "forget" in names:
            yield ("tool_calls", [{"id": "c1", "name": "forget", "args": {"what": "blue umbrella"}}])
        elif "turn off" in low and HOME_TOOL in names:
            yield ("tool_calls", [{"id": "c1", "name": HOME_TOOL, "args": {"request": user}}])
        elif "what time" in low:
            yield ("text", "It is noon.")
        else:
            yield ("text", f"Heard: {user}")


class _FakeConn:
    def __init__(self, room: str = "den") -> None:
        self.room = room
        self.sent: list[Any] = []

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)


class _InMemoryBrainBridge:
    """Connects a real satellite ``Session`` directly to a real ``HouseholdBrain`` with no sockets."""

    accepts_known_by = True
    accepts_turn_source = True
    accepts_voice_context = True

    def __init__(self, hh_brain: HouseholdBrain, hh_dev: Any, room: str, is_playing: Any) -> None:
        self._brain = hh_brain
        self._dev = hh_dev
        self._conn = _FakeConn(room)
        self._is_playing = is_playing
        self._identified: set[str] = set()
        self._seq = 0
        self.turns: list[dict[str, Any]] = []

    def plays_here(self) -> bool:
        return bool(self._brain._media is not None and self._brain._media.stop_here(self._conn.room) is not None)

    async def _ensure(self, acct: str) -> None:
        if acct not in self._identified:
            await self._brain.on_speaker_message(self._dev, self._conn, m.SpeakerIdentify(account=acct, score=0.9, method="voice"))  # type: ignore[arg-type]
            self._identified.add(acct)

    async def reply(
        self,
        text: str,
        history: list[dict[str, str]],
        access: TurnAccess,
        *,
        known_by: KnownBy | None = None,
        turn_source: str | None = None,
        listening_mode: str | None = None,
        reply_max_words: int | None = None,
    ) -> str:
        acct = access.person or UNKNOWN
        await self._ensure(acct)
        self._seq += 1
        tid = f"t-{self._seq}"
        limit = None if access.profile == "adult" else ("teen" if access.profile == "teen" else "restricted")
        voice = (m.SpeakerVoice(how=known_by.how, why=known_by.why or None, nearest=known_by.nearest or None, saved=known_by.saved, alike=known_by.alike)
                 if known_by is not None else None)
        playing = bool(self._is_playing())
        chunks: list[str] = []
        async for piece in self._brain.reply(
            conn=self._conn,
            device=self._dev,
            turn_id=tid,
            text=text,
            mode="normal",
            guest=False,
            child=False,
            speaker=m.TurnSpeaker(account=acct, voice=voice),
            privacy_hint=limit,
            listening_mode=listening_mode,
            reply_max_words=reply_max_words,
            turn_source=turn_source,
            playing=playing,
        ):
            chunks.append(str(piece))
        out = "".join(chunks)
        self.turns.append({"account": acct, "text": text, "turn_source": turn_source, "playing": playing, "reply": out})
        return out


def _people(tmp_path: Path) -> dict[str, Any]:
    return {
        "profiles": str(tmp_path / "voices.npz"),
        "unknown": UNKNOWN,
        "accounts": {"maya": MAYA},
    }


def _write_toml(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "sat.toml"
    p.write_text(body)
    return p


@pytest.mark.parametrize("cmd", ["check", "run"])
@pytest.mark.parametrize("kind", ["private", "shared"])
@pytest.mark.parametrize("behavior_line", ["", 'behavior = "careful"\n'])
def test_check_and_run_refuse_careful_without_people_in_private_and_shared_rooms(tmp_path: Path, capsys, cmd: str, kind: str, behavior_line: str) -> None:
    p = _write_toml(tmp_path, (
        '[device]\nhost = "sat.local"\n'
        f'[room]\nname = "Den"\nkind = "{kind}"\naccount = "{MAYA}"\n'
        '[core]\nurl = "wss://core.local/ws"\ndevice_id = "den-voice"\ntoken_env = "ESP_TOKEN"\n'
        '[stt]\nhost = "127.0.0.1"\nport = 10300\n'
        '[tts]\nhost = "127.0.0.1"\nport = 10200\n'
        '[while_playing]\nsources = ["media_player.den"]\n'
        f"{behavior_line}"
    ))
    rc = cli.main(["--config", str(p), cmd])
    err = capsys.readouterr().err
    assert rc == 2
    assert "careful" in err and "[people]" in err and "button" in err and "television" in err


@pytest.mark.parametrize("cmd", ["check", "run"])
@pytest.mark.parametrize("val", ["true", "false"])
def test_check_and_run_refuse_removed_ignore_unknown_with_delete_message(tmp_path: Path, capsys, cmd: str, val: str) -> None:
    p = _write_toml(tmp_path, (
        '[device]\nhost = "sat.local"\n'
        f'[room]\nname = "Den"\nkind = "shared"\naccount = "{UNKNOWN}"\n'
        '[core]\nurl = "wss://core.local/ws"\ndevice_id = "den-voice"\ntoken_env = "ESP_TOKEN"\n'
        '[stt]\nhost = "127.0.0.1"\nport = 10300\n'
        '[tts]\nhost = "127.0.0.1"\nport = 10200\n'
        f'[people]\nprofiles = "{tmp_path / "v.npz"}"\nunknown = "{UNKNOWN}"\n[people.accounts]\nmaya = "{MAYA}"\n'
        '[while_playing]\nsources = ["media_player.den"]\nbehavior = "careful"\n'
        f"ignore_unknown = {val}\n"
    ))
    rc = cli.main(["--config", str(p), cmd])
    err = capsys.readouterr().err
    assert rc == 2
    assert "ignore_unknown" in err and "delete" in err


def _build_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    room_kind: str,
    with_people: bool,
    stt_texts: list[str],
    linger_s: float = 0.25,
) -> tuple[Session, SceneDevice, _FakeHa, HouseholdBrain, _InMemoryBrainBridge, Tts]:
    srv = InMemoryAudioServer()
    monkeypatch.setattr(sat_session, "AudioServer", lambda loudspeaker=None: srv)
    dev = SceneDevice(srv, speed=40.0, wake_words=["okay_nabu"])

    sections: dict[str, Any] = {
        "wake_words": {"okay_nabu": MAYA if not with_people else UNKNOWN},
        "room": {"name": "Den", "kind": room_kind, "account": MAYA if room_kind == "private" else UNKNOWN},
        "listening": {"listen_s": 0.9},
        "while_playing": {
            "sources": ["media_player.den"],
            "behavior": "careful" if with_people else "button",
            "linger_s": linger_s,
        },
    }
    picker: Any = None
    if with_people:
        embed = SceneEmbedder()
        store = ProfileStore()
        store.enroll("maya", Role.ADULT, [embed(np.frombuffer(voice_pcm("maya", 1.5), "<i2").astype(np.float32) / 32768)])
        profiles_path = tmp_path / "voices.npz"
        store.save(profiles_path)
        sections["people"] = {"profiles": str(profiles_path), "unknown": UNKNOWN, "accounts": {"maya": MAYA}}
    cfg = config(**sections)

    hh_raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "hh"),
        "devices": [{
            "device_id": "den-voice",
            "token_sha256": hashlib.sha256(b"tok").hexdigest(),
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                MAYA: {"person": "Maya", "ceiling": "adult"},
                UNKNOWN: {"person": "Guest", "ceiling": "unknown"},
            },
        }],
        "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:9998", "dry_run": True},
    }
    hh_cfg = parse_household_config(hh_raw)
    hh_brain = HouseholdBrain(hh_cfg)
    ha = _FakeHa()
    hh_brain._local_llm = _ScriptedLlm()  # type: ignore[assignment]
    hh_brain._hosted_llm = None
    hh_brain._ha = ha  # type: ignore[assignment]
    hh_brain._home = HomeTool(ha)  # type: ignore[arg-type]
    hh_brain._home.refresh()
    media = MediaTool(ha, MediaConfig(speakers={"den": "media_player.den"}, default_room="den"))  # type: ignore[arg-type]
    hh_brain._media = media
    hh_brain._quieter = media

    playing_ref: list[Any] = [lambda: False]
    bridge = _InMemoryBrainBridge(hh_brain, hh_cfg.web_devices()["den-voice"], "den", lambda: playing_ref[0]())
    if with_people:
        assert cfg.people is not None
        picker = SavedVoices(cfg.people.profiles, cfg.people.accounts, cfg.people.unknown, _maker(cfg.people, SceneEmbedder(), bridge, lambda: 0.0))
    tts = Tts(seconds=0.1)
    s = Session(cfg, environ={"ESP_TOKEN": "tok"}, stt=Stt(*stt_texts), tts=tts, picker=picker, brain=bridge,
                vad_factory=EnergyVad, stand_in=dev)
    playing_ref[0] = lambda: s.playback.active
    return s, dev, ha, hh_brain, bridge, tts


@pytest.mark.parametrize("room_kind", ["private", "shared"])
@in_a_loop
async def test_e2e_with_profiles_covers_wake_followup_button_recognized_confirm_stop_and_linger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, room_kind: str,
) -> None:
    texts = [
        "turn off all the lights",  # 1. TV wake unknown -> dropped
        "turn off the den light",   # 2. TV wake recognized Maya -> HA converse
        "what time is it",          # 3. TV button unknown -> answered (restricted)
        "turn off all the lights",  # 4. TV button unknown trying lights -> no HA call
        "forget my blue umbrella",  # 5. Maya asks to forget -> open confirmation
        "yes",                      # 6. Short unrecognized "yes" (wake) -> dropped, NOT forgotten
        "stop",                     # 7. Unrecognized "stop" while our music plays -> HA media_stop
        "pause",                    # 8. Unrecognized "pause" while our music plays -> HA media_pause
        "turn off all the lights",  # 9. During linger_s after TV stops -> still dropped
        "what time is it",          # 10. After linger_s expires -> answered again
    ]
    s, dev, ha, hh_brain, bridge, tts = _build_e2e(tmp_path, monkeypatch, room_kind=room_kind, with_people=True, stt_texts=texts, linger_s=0.25)
    assert hh_brain._memory_policy is not None
    hh_brain._memory_policy.append(Event(
        session_id="s0", said_by="Maya", kind="remember", text="Maya left the blue umbrella by the door",
        turn_id="t0", visibility="household",
    ))
    hh_brain._memory_policy.flush()
    task = asyncio.create_task(s.run())
    await until(lambda: s.transport.problem is None)
    try:
        s._playback_heard(True)

        # 1. wake word + unrecognized voice -> dropped, zero HA requests.
        await dev.wake("Okay Nabu")
        await dev.say(voice_pcm("stranger", 1.5))
        await until(lambda: dev.state == "IDLE")
        await asyncio.sleep(0.15)
        assert ha.converse_calls == [] and tts.said == []

        # 2. Recognized voice (Maya) wakes while TV plays -> reaches HA.
        await dev.wake("Okay Nabu")
        await dev.say(voice_pcm("maya", 1.5))
        await until(lambda: [c.lower() for c in ha.converse_calls] == ["turn off the den light"] and dev.state == "IDLE")
        assert len(tts.said) == 1

        # 3. Button press + unrecognized voice -> answered.
        await dev.wake(None)
        await dev.say(voice_pcm("stranger", 2.8))
        await until(lambda: len(tts.said) == 2 and dev.state == "IDLE")
        assert "noon" in tts.said[-1].lower()

        # 4. Button press + unrecognized voice asking for lights -> answered, zero HA light calls.
        await dev.wake(None)
        await dev.say(voice_pcm("stranger", 2.8))
        await until(lambda: len(tts.said) == 3 and dev.state == "IDLE")
        assert [c.lower() for c in ha.converse_calls] == ["turn off the den light"]

        # 5 & 6. Open confirmation + short unrecognized "yes" -> dropped, memory untouched.
        await dev.wake("Okay Nabu")
        await dev.say(voice_pcm("maya", 1.5))
        await until(lambda: len(tts.said) == 4 and dev.state == "IDLE")
        assert "Shall I forget" in tts.said[-1]
        await dev.wake("Okay Nabu")
        await dev.say(voice_pcm("stranger", 0.5))
        await until(lambda: dev.state == "IDLE")
        await asyncio.sleep(0.15)
        assert len(tts.said) == 4
        assert any("blue umbrella" in e.text for e in hh_brain._memory_policy.search("blue umbrella", Viewer("Maya", local=True, guest=False)))

        # 7 & 8. "stop" and "pause" while our own music plays -> still works for unrecognized voice.
        assert hh_brain._media is not None
        for word in ("stop", "pause"):
            ha.media_calls.clear()
            ha.states["media_player.den"]["state"] = "playing"
            with hh_brain._media._lock:
                hh_brain._media._plays.add("media_player.den")
            await dev.wake("Okay Nabu")
            await dev.say(voice_pcm("stranger", 0.5))
            await until(lambda word=word: ha.media_calls == [(f"media_player/media_{word}", "media_player.den")] and dev.state == "IDLE")

        # 9. linger_s after TV stops: immediately after playback ends, unrecognized voice is still dropped.
        s._playback_heard(False)
        await dev.wake("Okay Nabu")
        await dev.say(voice_pcm("stranger", 1.5))
        await until(lambda: dev.state == "IDLE")
        await asyncio.sleep(0.05)
        assert [c.lower() for c in ha.converse_calls] == ["turn off the den light"]

        # 10. After linger_s passes, playback mode is off and unknown voice is answered again.
        await asyncio.sleep(0.35)
        said_before = len(tts.said)
        await dev.wake("Okay Nabu")
        await dev.say(voice_pcm("stranger", 1.5))
        await until(lambda: len(tts.said) == said_before + 1 and dev.state == "IDLE")
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)
        await hh_brain.shutdown()


@in_a_loop
async def test_e2e_followup_while_tv_starts_drops_unrecognized_yes_to_open_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    started_second = asyncio.Event()
    release_second = asyncio.Event()

    class _GatedStt(Stt):
        def __init__(self) -> None:
            super().__init__("forget my blue umbrella", "yes")
            self.calls = 0

        async def transcribe(self, pcm: bytes) -> str:
            self.calls += 1
            if self.calls == 2:
                started_second.set()
                await release_second.wait()
            return await super().transcribe(pcm)

    s, dev, _ha, hh_brain, _bridge, tts = _build_e2e(tmp_path, monkeypatch, room_kind="shared", with_people=True, stt_texts=[], linger_s=0.2)
    s.core._stt = _GatedStt()
    assert hh_brain._memory_policy is not None
    hh_brain._memory_policy.append(Event(
        session_id="s0", said_by="Maya", kind="remember", text="Maya left the blue umbrella by the door",
        turn_id="t0", visibility="household",
    ))
    hh_brain._memory_policy.flush()
    task = asyncio.create_task(s.run())
    await until(lambda: s.transport.problem is None)
    try:
        # TV off: Maya asks to forget -> assistant asks "Shall I forget it?" and opens follow-up listening.
        await dev.wake("Okay Nabu")
        await dev.say(voice_pcm("maya", 1.5))
        await until(lambda: len(tts.said) == 1 and dev.state == "STREAMING_MICROPHONE")
        assert "Shall I forget" in tts.said[0]

        # Short unrecognized "yes" arrives in follow-up; TV turns on while STT runs -> dropped, not forgotten.
        await dev.say(voice_pcm("stranger", 0.6))
        await asyncio.wait_for(started_second.wait(), 5)
        s._playback_heard(True)
        release_second.set()
        await until(lambda: dev.state == "IDLE")
        await asyncio.sleep(0.15)
        assert len(tts.said) == 1
        assert any("blue umbrella" in e.text for e in hh_brain._memory_policy.search("blue umbrella", Viewer("Maya", local=True, guest=False)))
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)
        await hh_brain.shutdown()


@pytest.mark.parametrize("room_kind", ["private", "shared"])
@in_a_loop
async def test_e2e_without_profiles_button_mode_blocks_wake_answers_button_and_lingers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, room_kind: str,
) -> None:
    texts = ["turn off the den light", "what time is it"]
    s, dev, ha, hh_brain, _bridge, tts = _build_e2e(tmp_path, monkeypatch, room_kind=room_kind, with_people=False, stt_texts=texts, linger_s=0.25)
    task = asyncio.create_task(s.run())
    await until(lambda: s.transport.problem is None)
    try:
        await until(lambda: dev.words == ["okay_nabu"])
        s._playback_heard(True)
        await until(lambda: dev.words == [])

        # Wake word is refused while TV plays -> zero HA calls.
        await dev.wake("Okay Nabu")
        assert dev.state == "IDLE" and ha.converse_calls == []

        # Button press works: private room reaches HA; shared room stays guest/unknown (no HA change).
        await dev.wake(None)
        await dev.say(voice_pcm("maya", 1.5))
        await until(lambda: len(tts.said) == 1 and dev.state == "IDLE")
        if room_kind == "private":
            assert [c.lower() for c in ha.converse_calls] == ["turn off the den light"]
        else:
            assert ha.converse_calls == []

        # During linger_s wake words stay off; after linger_s they return.
        s._playback_heard(False)
        await asyncio.sleep(0.05)
        assert dev.words == []
        await until(lambda: dev.words == ["okay_nabu"], 2.0)
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)
        await hh_brain.shutdown()


@in_a_loop
async def test_unreadable_source_keeps_state_briefly_then_clears_and_never_hides_other_playing_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. HaClient.any_playing with an unreadable source alone vs alongside a playing source or soundbar PCM.
    responses: dict[str, Any] = {}

    def fake_req(_method: str, path: str, _body: Any = None) -> dict[str, Any]:
        entity = path.rsplit("/", 1)[-1]
        val = responses[entity]
        if isinstance(val, Exception):
            raise val
        return {"entity_id": entity, "state": val, "attributes": {}}

    client = HaClient(token="t", url="http://127.0.0.1:8123", dry_run=True)
    monkeypatch.setattr(client, "_req", fake_req)

    responses["media_player.tv"] = HaError("timeout")
    assert client.any_playing(["media_player.tv"]) is None
    responses["media_player.tv"] = "unavailable"
    assert client.any_playing(["media_player.tv"]) is None
    # Unreadable media_player + soundbar PCM still counts as playing (fail cautious).
    responses["sensor.bar_audio_input_format"] = "PCM 2.0"
    assert client.any_playing(["media_player.tv", "sensor.bar_audio_input_format"]) is True
    # Unreadable media_player + another readable playing media_player still counts as playing.
    responses["media_player.box"] = "playing"
    assert client.any_playing(["media_player.tv", "media_player.box"]) is True

    # 2. Through watch_players -> Session._playback_heard: 2 failed reads keep playing on; 3rd clears it.
    monkeypatch.setattr(ws_server, "WATCH_EVERY_S", 0.01)
    sequence: list[bool | None] = [True, None, None, None]
    reads = 0

    class _WatchBrain:
        async def any_playing(self, _players: list[str]) -> bool | None:
            nonlocal reads
            idx = min(reads, len(sequence) - 1)
            reads += 1
            return sequence[idx]

    cfg = config(room={"kind": "private"}, while_playing={"sources": ["media_player.tv"], "behavior": "button", "linger_s": 0.0})
    s = Session(cfg, environ={"ESP_TOKEN": "tok"}, stt=Stt(), tts=Tts(), brain=SimpleNamespace(),
                vad_factory=EnergyVad, make_client=FakeDevice().client)
    seen: list[bool] = []

    class _StubConn:
        def __init__(self) -> None:
            self.watch = ["media_player.tv"]
            self.cfg = SimpleNamespace(brain=_WatchBrain())

        async def send_msg(self, msg: Any) -> None:
            if isinstance(msg, m.PlaybackState):
                seen.append(msg.on)
                s._playback_heard(msg.on)

    watcher = asyncio.create_task(ws_server.Connection.watch_players(_StubConn()))  # type: ignore[arg-type]
    try:
        await until(lambda: seen == [True, False], 2.0)
        assert s.playback.active is False
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


@in_a_loop
async def test_core_brain_sends_playing_flag_on_turn_start():
    sent: list[dict[str, Any]] = []
    playing_now = [True]
    core_cfg = CoreConfig(url="wss://core.example/ws", device_id="kitchen-voice", token_env="T")
    brain = CoreBrain(
        core_cfg, "tok", room="living room",
        session=_FakeSession(sent, "kitchen-someone"),  # type: ignore[arg-type]
        watch=("media_player.den",),
        is_playing=lambda: playing_now[0],
    )
    access = TurnAccess(profile="unknown", caps=Cap.LOCAL_ANSWER, device_profile=DeviceProfile.CHILD,
                        basis="gateway", person="kitchen-someone")
    await brain.reply("turn off all the lights", [], access, turn_source="wake")
    playing_now[0] = False
    await brain.reply("turn off all the lights", [], access, turn_source="wake")
    starts = [msg for msg in sent if msg["type"] == "turn.start"]
    assert [s["playing"] for s in starts] == [True, False]
    assert [s["turn_source"] for s in starts] == ["wake", "wake"]
    await brain.close()

    sent2: list[dict[str, Any]] = []
    brain2 = CoreBrain(
        core_cfg, "tok", room="living room",
        session=_FakeSession(sent2, "kitchen-someone"),  # type: ignore[arg-type]
    )
    await brain2.reply("hello", [], access)
    starts2 = [msg for msg in sent2 if msg["type"] == "turn.start"]
    assert "playing" not in starts2[0]
    await brain2.close()


@in_a_loop
async def test_satellite_session_wires_playback_active_into_turn_start(tmp_path: Path):
    sent: list[dict[str, Any]] = []
    cfg = config(
        people=_people(tmp_path),
        while_playing={"sources": ["media_player.den"], "behavior": "careful"},
    )

    class _FakePicker:
        accepts_defer = True
        known_by = None

        async def pick(self, _pcm: bytes, *, defer: bool = False, **_kw: str) -> str:
            return UNKNOWN

    s = Session(cfg, environ={"ESP_TOKEN": "tok"}, stt=Stt("turn off all the lights"), tts=Tts(),
                picker=_FakePicker(), vad_factory=EnergyVad, make_client=FakeDevice().client, retry_s=0.05)
    s._brain._session = _FakeSession(sent, UNKNOWN)
    s._brain._owns_session = False
    access = TurnAccess(profile="unknown", caps=Cap.LOCAL_ANSWER, device_profile=DeviceProfile.CHILD,
                        basis="gateway", person=UNKNOWN)
    try:
        s._playback_heard(True)
        await s._brain.reply("turn off all the lights", [], access, turn_source="wake")
        s._playback_heard(False)
        s.playback = s.playback.__class__(s.playback.settings, clock=lambda: 1e9)
        await s._brain.reply("turn off all the lights", [], access, turn_source="wake")
        starts = [msg for msg in sent if msg["type"] == "turn.start"]
        assert [st["playing"] for st in starts] == [True, False]
        assert [st["turn_source"] for st in starts] == ["wake", "wake"]
    finally:
        await s._brain.close()


@in_a_loop
async def test_web_client_forwards_playing_flag_to_brain():
    seen: list[dict[str, Any]] = []

    class _RecordingBrain:
        async def on_turn_start(self, *_a: Any, **_kw: Any) -> None:
            return None

        async def reply(self, **kwargs: Any):
            seen.append(kwargs)
            yield "ok"

    class _StubConn(ws_server.Connection):
        def __init__(self) -> None:
            self.cfg = SimpleNamespace(brain=_RecordingBrain(), time_scale=1.0)
            self.device = SimpleNamespace(
                device_id="den-voice", gateway=True, default_mode="normal", guest=False, child=False,
            )
            self.audio = None
            self.reply_turn = None
            self.reply_task = None
            self.capped = None
            self.sent_mode = None
            self.smoke = False
            self.sent: list[Any] = []

        async def send_msg(self, msg: Any) -> None:
            self.sent.append(msg)

    conn = _StubConn()
    speaker = m.TurnSpeaker(account="den-pat", voice=m.SpeakerVoice("voice"))
    for tid, flag in (("t-true", True), ("t-false", False), ("t-none", None)):
        await conn.on_turn_start(m.TurnStart(tid, "text", text="hello", speaker=speaker, turn_source="wake", playing=flag))
        assert conn.reply_task is not None
        await conn.reply_task

    assert seen[0]["playing"] is True
    assert seen[1]["playing"] is False
    assert "playing" not in seen[2]
