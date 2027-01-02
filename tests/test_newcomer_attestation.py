"""End-to-end tests for voice-newcomer role attestation from CoreBrain to HouseholdBrain.

Runs the real satellite client (``CoreBrain`` / ``build_people_wiring``) over the real client-protocol
handler (``web_client.server.Connection``) into the real ``HouseholdBrain`` using an in-process queue
WebSocket pair so no loopback sockets are required.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
import numpy as np
import pytest
from household_admin.live import RealLive
from household_admin.operations.people import people_list
from household_admin.store import Draft
from onmysayso_client.core_brain import SPOKEN_ERRORS, CoreBrain
from onmysayso_client.hearing import CallAccountPicker, CeilingPicker
from onmysayso_client.people import People, build_people_wiring, voice_ceiling
from onmysayso_client.settings import CoreConfig
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier
from onmysayso_voice.transport.access import access_for
from onmysayso_voice.transport.types import TurnCheck
from web_client.server import Connection, Device, RefusedLogins

_ROOT = Path(__file__).resolve().parents[1]
_CORE = str(_ROOT / "core-py")
if _CORE not in sys.path:
    sys.path.append(_CORE)

from household.brain import HouseholdBrain  # noqa: E402
from household.config import AttestedAccount, GatewayConfig, parse_config  # noqa: E402
from household.gateway import GatewayRegistry, caps_for  # noqa: E402

TOKEN = "SAT_TEST_TOKEN_NEWCOMER_1234"
ALEX_ACCT = "k-alex"
ROBIN_ACCT = "voice-robin-a1b2c3d4"


def _sha256(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_core(tmp_path: Path, *, gateway_overrides: dict[str, Any] | None = None) -> tuple[HouseholdBrain, dict[str, Device], list[tuple[str, bool]]]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "gateway": gateway_overrides or {"allow_voice_newcomers": True},
        "devices": [
            {
                "device_id": "kitchen",
                "token_sha256": _sha256(TOKEN),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    ALEX_ACCT: {"person": "Alex", "ceiling": "adult"},
                },
            },
            {
                "device_id": "plain-web",
                "token_sha256": _sha256("PLAIN_TOKEN"),
                "user": "Alex",
                "ceiling": "adult",
                "gateway": False,
            },
        ],
    }
    cfg = parse_config(raw)
    core = HouseholdBrain(cfg)
    light_calls: list[tuple[str, bool]] = []
    orig_ha = core._places["home"].ha
    assert orig_ha is not None
    orig_light = orig_ha.light

    def spy_light(entity_id: str, on: bool) -> Any:
        light_calls.append((entity_id, on))
        return orig_light(entity_id, on)

    orig_ha.light = spy_light  # type: ignore[method-assign]
    devices = {
        "kitchen": Device(
            device_id="kitchen",
            token_sha256=bytes.fromhex(_sha256(TOKEN)),
            gateway=True,
            user=None,
            default_mode="normal",
            shared=True,
            child=False,
        ),
        "plain-web": Device(
            device_id="plain-web",
            token_sha256=bytes.fromhex(_sha256("PLAIN_TOKEN")),
            gateway=False,
            user="Alex",
            default_mode="normal",
            shared=False,
            child=False,
        ),
    }
    return core, devices, light_calls


class _LightLLM:
    """Fake model that inspects offered tools, tries office_light when asked, and reports what happened."""

    def __init__(self) -> None:
        self.offered: list[set[str]] = []

    def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
        names = {t["function"]["name"] for t in (tools or [])}
        if any(msg.get("role") == "tool" for msg in messages):
            tool_msg = [msg for msg in messages if msg.get("role") == "tool"][-1]
            yield ("text", f"Light result: {tool_msg['content']}")
            return
        self.offered.append(names)
        if "office_light" in names:
            yield ("calls", [{"id": "c1", "name": "office_light", "args": {"on": True}}])
            return
        yield ("text", "I cannot control lights right now.")


class _InProcessWs:
    """Minimal aiohttp-like client WebSocket wired directly to ``web_client.server.Connection``."""

    def __init__(self, conn: Connection, server_out: asyncio.Queue[str | None]) -> None:
        self._conn = conn
        self._server_out = server_out
        self.closed = False
        self.sent_frames: list[dict[str, Any]] = []
        self._response = SimpleNamespace(
            history=(),
            connection=SimpleNamespace(
                transport=SimpleNamespace(get_extra_info=lambda name: ("127.0.0.1", 12345) if name == "peername" else None)
            ),
        )
        self._handshake_done = False

    async def send_str(self, data: str) -> None:
        self.sent_frames.append(json.loads(data))
        if not self._handshake_done:
            self._handshake_done = True
            self._conn._receive = self._once_receive(data)  # type: ignore[method-assign]
            await self._conn.handshake()
        else:
            await self._conn.on_text(data)

    @staticmethod
    def _once_receive(text: str) -> Any:
        done = False

        async def _recv() -> dict[str, Any]:
            nonlocal done
            if not done:
                done = True
                return {"type": "websocket.receive", "text": text}
            return {"type": "websocket.disconnect"}

        return _recv

    async def receive(self) -> Any:
        item = await self._server_out.get()
        if item is None:
            self.closed = True
            return SimpleNamespace(type=aiohttp.WSMsgType.CLOSE, data=None)
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=item)

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self._server_out.put(None)
            await self._conn.shutdown()


def _make_server_conn(
    core: HouseholdBrain,
    devices: dict[str, Device],
    *,
    encrypted: bool = True,
    has_origin: bool = False,
) -> tuple[Connection, asyncio.Queue[str | None]]:
    server_out: asyncio.Queue[str | None] = asyncio.Queue()

    async def _send(ev: dict[str, Any]) -> None:
        if "text" in ev:
            await server_out.put(ev["text"])

    async def _recv() -> dict[str, Any]:
        return {"type": "websocket.disconnect"}

    cfg = SimpleNamespace(
        brain=core,
        limits={
            "max_text_chars": 2000,
            "max_text_frame_bytes": 16384,
            "max_audio_frame_bytes": 65536,
            "max_turn_audio_s": 60,
            "max_control_per_s": 100,
            "max_audio_bytes_per_s": 100_000,
        },
        version=None,
        hello_timeout_s=5.0,
        devices=devices,
        clock=lambda: 1.0,
    )
    conn = Connection(
        cfg,  # type: ignore[arg-type]
        _recv,
        _send,
        peer="127.0.0.1",
        encrypted=encrypted,
        has_origin=has_origin,
        refused=RefusedLogins(cfg.clock, devices),
    )
    return conn, server_out


class _InProcessSession:
    def __init__(self, core: HouseholdBrain, devices: dict[str, Device]) -> None:
        self._core = core
        self._devices = devices
        self.sockets: list[_InProcessWs] = []
        self.closed = False
        self.trust_env = False
        self._default_proxy = None

    async def ws_connect(self, _url: str, **_kwargs: Any) -> _InProcessWs:
        conn, server_out = _make_server_conn(self._core, self._devices)
        ws = _InProcessWs(conn, server_out)
        self.sockets.append(ws)
        return ws

    async def close(self) -> None:
        self.closed = True


def _write_profiles(path: Path, *, robin_role: Role | None = Role.ADULT) -> None:
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0], dtype=np.float32)])
    if robin_role is not None:
        store.enroll("robin", robin_role, [np.array([0.0, 1.0], dtype=np.float32)])
        store.mark_introduced("robin", by="alex", day="2026-12-31", at=1.0, account=ROBIN_ACCT)
    store.save(path)


class _FakeVoiceInner:
    """Picker stub returning Robin's introduced account with realistic voice evidence."""

    def __init__(self, account: str = ROBIN_ACCT, how: str = "voice") -> None:
        self.account = account
        self.known_by = KnownBy(how, saved=("alex", "robin"), alike=True)
        self.certain = True
        self.alike = True

    async def pick(self, _pcm: bytes, **_kwargs: Any) -> str:
        return self.account


def _build_satellite_brain(
    tmp_path: Path,
    core: HouseholdBrain,
    devices: dict[str, Device],
    profiles: Path,
    *,
    people: People | None = None,
    reidentify_min_score: float = 0.6,
    turn_timeout_s: float = 10.0,
) -> tuple[CoreBrain, CeilingPicker, _InProcessSession]:
    sess = _InProcessSession(core, devices)
    cfg = CoreConfig(
        "ws://127.0.0.1:8765/ws",
        "kitchen",
        "SAT_TOKEN",
        reidentify_min_score=reidentify_min_score,
        turn_timeout_s=turn_timeout_s,
    )
    cb = CoreBrain(cfg, TOKEN, room="kitchen", session=sess)  # type: ignore[arg-type]
    if people is None:
        people = People(profiles, "campplus", {"alex": ALEX_ACCT}, "k-someone", 0.4, 0.05, 180.0)
    picker, _ = build_people_wiring(
        people,
        cb,
        private=False,
        unknown_ceiling=Tier.RESTRICTED,
        picker=_FakeVoiceInner(),  # type: ignore[arg-type]
    )
    assert isinstance(picker, CeilingPicker)
    return cb, picker, sess


def test_adult_newcomer_can_use_light_and_never_gets_high_harm(tmp_path: Path) -> None:
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=Role.ADULT)
    core, devices, light_calls = _make_core(tmp_path, gateway_overrides={"allow_voice_newcomers": True, "attested_adult_caps": "all"})
    llm = _LightLLM()
    core._local_llm = llm  # type: ignore[assignment]
    core._hosted_llm = None
    cb, picker, sess = _build_satellite_brain(tmp_path, core, devices, profiles)

    async def run() -> None:
        try:
            cb.voice_newcomer_most = "adult"  # as after the connection made at startup
            acct = await picker.pick(b"")
            assert acct == ROBIN_ACCT and picker.ceiling is Tier.ADULT
            access = access_for(Tier.ADULT, None)
            access = type(access)(**{**access.__dict__, "person": acct})
            reply = await cb.reply(
                "Turn on the office light", [], access,
                check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                known_by=picker.known_by,
                turn_source="wake",
            )
            assert "Light result:" in reply
            assert light_calls == [("light.office_lamp", True)]
            assert "office_light" in llm.offered[0]
            # Wire frame actually sent introduced_role="adult".
            ident_frames = [f for f in sess.sockets[0].sent_frames if f.get("type") == "speaker.identify"]
            assert len(ident_frames) == 1 and ident_frames[0]["introduced_role"] == "adult"
            # Even with attested_adult_caps="all", HIGH_HARM is never granted to a voice newcomer.
            state = next(iter(core._sessions.values()))
            assert state.gateway is not None
            view = state.gateway.view_for(ROBIN_ACCT)
            assert view.ceiling == "adult"
            assert (view.caps & HIGH_HARM) == Cap.NONE
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())


def test_adult_newcomer_respects_household_caps_and_allow_switch(tmp_path: Path) -> None:
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=Role.ADULT)

    # Restricted attested_adult_caps denies DEVICE_CONTROL even for an attested adult newcomer.
    core_cap, devices_cap, light_calls_cap = _make_core(
        tmp_path / "cap",
        gateway_overrides={"allow_voice_newcomers": True, "attested_adult_caps": ["LOCAL_ANSWER"]},
    )
    llm_cap = _LightLLM()
    core_cap._local_llm = llm_cap  # type: ignore[assignment]
    core_cap._hosted_llm = None
    cb_cap, picker_cap, _ = _build_satellite_brain(tmp_path / "cap", core_cap, devices_cap, profiles)

    # allow_voice_newcomers=False refuses the attested adult newcomer completely.
    core_off, devices_off, _ = _make_core(
        tmp_path / "off",
        gateway_overrides={"allow_voice_newcomers": False},
    )
    cb_off, picker_off, _ = _build_satellite_brain(tmp_path / "off", core_off, devices_off, profiles)

    async def run() -> None:
        try:
            acct = await picker_cap.pick(b"")
            access = access_for(Tier.ADULT, None)
            access = type(access)(**{**access.__dict__, "person": acct})
            reply = await cb_cap.reply(
                "Turn on the office light", [], access,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker_cap.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply
            assert light_calls_cap == []
            assert "office_light" not in llm_cap.offered[0]

            acct_off = await picker_off.pick(b"")
            access_off = access_for(Tier.ADULT, None)
            access_off = type(access_off)(**{**access_off.__dict__, "person": acct_off})
            reply_off = await cb_off.reply(
                "Turn on the office light", [], access_off,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker_off.known_by, turn_source="wake",
            )
            assert reply_off == SPOKEN_ERRORS["not_identified"]
        finally:
            await cb_cap.close()
            await core_cap.shutdown()
            await cb_off.close()
            await core_off.shutdown()

    asyncio.run(run())


def test_unattested_newcomer_account_cannot_use_light(tmp_path: Path) -> None:
    core, devices, light_calls = _make_core(tmp_path)
    llm = _LightLLM()
    core._local_llm = llm  # type: ignore[assignment]
    core._hosted_llm = None
    sess = _InProcessSession(core, devices)
    # CoreBrain with NO introduced_role_source sends speaker.identify without introduced_role.
    cb = CoreBrain(CoreConfig("ws://127.0.0.1:8765/ws", "kitchen", "SAT_TOKEN"), TOKEN, room="kitchen", session=sess)  # type: ignore[arg-type]

    async def run() -> None:
        try:
            access = access_for(Tier.ADULT, None)
            access = type(access)(**{**access.__dict__, "person": ROBIN_ACCT})
            reply = await cb.reply(
                "Turn on the office light", [], access,
                check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                turn_source="wake",
            )
            assert "cannot control lights" in reply
            assert light_calls == []
            assert "office_light" not in llm.offered[0]
            ident_frames = [f for f in sess.sockets[0].sent_frames if f.get("type") == "speaker.identify"]
            assert len(ident_frames) == 1 and "introduced_role" not in ident_frames[0]
            state = next(iter(core._sessions.values()))
            assert state.gateway is not None
            assert state.gateway.view_for(ROBIN_ACCT).ceiling == "unknown"
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())


def test_non_gateway_attestation_refused(tmp_path: Path) -> None:
    core, devices, _ = _make_core(tmp_path)
    conn, server_out = _make_server_conn(core, devices)

    async def run() -> None:
        try:
            conn.device = devices["plain-web"]
            await conn.on_text(
                m.encode(m.SpeakerIdentify(account=ROBIN_ACCT, method="voice", score=0.9, introduced_role="adult"))
            )
            raw = await server_out.get()
            assert raw is not None
            reply = json.loads(raw)
            assert reply["type"] == "error" and reply["code"] == "bad_message" and reply["fatal"] is False
            assert core._sessions == {}
        finally:
            await core.shutdown()

    asyncio.run(run())


def test_attestation_for_configured_account_refused(tmp_path: Path) -> None:
    core, devices, _ = _make_core(tmp_path)
    conn, server_out = _make_server_conn(core, devices)

    async def run() -> None:
        try:
            conn.device = devices["kitchen"]
            await core.on_connect(devices["kitchen"], conn)
            for bad_acct in (ALEX_ACCT, "voice-alex-a1b2c3d4", "voice-kitchen-a1b2c3d4"):
                await conn.on_text(
                    m.encode(m.SpeakerIdentify(account=bad_acct, method="voice", score=0.95, introduced_role="adult"))
                )
                raw = await server_out.get()
                assert raw is not None
                msg = m.parse_server(raw)
                assert msg == m.SpeakerState(account=bad_acct, state="unknown", reason="identify_refused")
            st = core._conn_state(devices["kitchen"], conn)
            assert st.gateway is not None
            assert st.gateway.view_for(ALEX_ACCT).state.value == "none"
            assert not st.gateway.has_slot("voice-alex-a1b2c3d4")
        finally:
            await core.shutdown()

    asyncio.run(run())


def test_role_lowered_takes_effect_on_open_connection(tmp_path: Path) -> None:
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=Role.ADULT)
    core, devices, light_calls = _make_core(tmp_path)
    llm = _LightLLM()
    core._local_llm = llm  # type: ignore[assignment]
    core._hosted_llm = None
    cb, picker, sess = _build_satellite_brain(tmp_path, core, devices, profiles)

    async def run() -> None:
        try:
            cb.voice_newcomer_most = "adult"  # as after the connection made at startup
            # Turn 1: adult -> light works on socket 0.
            acct = await picker.pick(b"")
            assert acct == ROBIN_ACCT and picker.ceiling is Tier.ADULT
            access_adult = access_for(Tier.ADULT, None)
            access_adult = type(access_adult)(**{**access_adult.__dict__, "person": acct})
            reply1 = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "Light result:" in reply1 and len(light_calls) == 1
            assert len(sess.sockets) == 1
            ws = sess.sockets[0]
            state = next(iter(core._sessions.values()))
            assert state.gateway is not None
            old_view, old_valid = state.gateway.snapshot_for_turn(ROBIN_ACCT)
            assert old_view.ceiling == "adult" and old_valid() is True

            # Turn 2: lower to TEEN on the SAME open connection (lights allowed, WEB_EGRESS stripped by policy).
            _write_profiles(profiles, robin_role=Role.TEEN)
            await picker.pick(b"")
            assert picker.introduced_role_for(ROBIN_ACCT) == "teen"
            access_teen = access_for(Tier.TEEN, None)
            access_teen = type(access_teen)(**{**access_teen.__dict__, "person": acct})
            reply2 = await cb.reply(
                "Turn on the office light", [], access_teen,
                check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "Light result:" in reply2 and len(light_calls) == 2
            assert old_valid() is False
            assert len(sess.sockets) == 1 and not ws.closed
            assert "web_search" not in llm.offered[1]
            teen_view, teen_valid = state.gateway.snapshot_for_turn(ROBIN_ACCT)
            assert teen_view.ceiling == "teen" and not (teen_view.caps & HIGH_HARM)
            assert teen_valid() is True

            # Turn 3: lower to CHILD on the SAME open connection -> light refused immediately.
            _write_profiles(profiles, robin_role=Role.CHILD)
            await picker.pick(b"")
            assert picker.introduced_role_for(ROBIN_ACCT) == "child"
            # Even with adult access passed by caller, the core drops rights via introduced_role="child".
            reply3 = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply3 and len(light_calls) == 2
            assert teen_valid() is False
            assert "office_light" not in llm.offered[2]
            child_view, child_valid = state.gateway.snapshot_for_turn(ROBIN_ACCT)
            assert child_view.ceiling == "child" and child_valid() is True

            # Turn 4: remove introduction record (absent attestation) on the SAME open connection -> unknown.
            _write_profiles(profiles, robin_role=None)
            await picker.pick(b"")
            assert picker.introduced_role_for(ROBIN_ACCT) is None
            # Even if caller passes adult access, core drops slot to unknown because introduced_role is omitted.
            reply4 = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply4 and len(light_calls) == 2
            assert child_valid() is False
            assert "office_light" not in llm.offered[3]
            assert state.gateway.view_for(ROBIN_ACCT).ceiling == "unknown"
            assert len(sess.sockets) == 1
            roles_sent = [f.get("introduced_role") for f in ws.sent_frames if f.get("type") == "speaker.identify"]
            assert roles_sent == ["adult", "teen", "child", None]
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())


def test_lower_role_drops_grant_even_below_identify_min_score() -> None:
    cfg = GatewayConfig(allow_voice_newcomers=True, identify_min_score=0.7)
    reg = GatewayRegistry({ALEX_ACCT: AttestedAccount(person="Alex", ceiling="adult")}, cfg, reserved_people=("Alex",))
    assert reg.identify(ROBIN_ACCT, score=0.9, method="voice", introduced_role="adult") == m.SpeakerState(
        ROBIN_ACCT, "identified", "identified"
    )
    view_adult, valid_adult = reg.snapshot_for_turn(ROBIN_ACCT)
    assert view_adult.ceiling == "adult" and valid_adult() is True

    # Low-score identify with lower role returns identify_refused AND still drops rights immediately.
    ref = reg.identify(ROBIN_ACCT, score=0.2, method="voice", introduced_role="child")
    assert ref is not None and ref.reason == "identify_refused"
    assert valid_adult() is False
    assert reg.view_for(ROBIN_ACCT).ceiling == "child"
    assert reg.view_for(ROBIN_ACCT).caps == PROFILES["child"]

    # Low-score identify with absent attestation drops child -> unknown immediately.
    ref2 = reg.identify(ROBIN_ACCT, score=0.2, method="voice", introduced_role=None)
    assert ref2 is not None and ref2.reason == "identify_refused"
    assert reg.view_for(ROBIN_ACCT).ceiling == "unknown"


@pytest.mark.parametrize("household_kind, lights", [("adult", True), ("child", False)])
def test_admin_people_list_matches_core_for_adult_newcomer(tmp_path: Path, household_kind: str, lights: bool) -> None:
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=Role.ADULT)
    sat_toml = (
        f'[device]\nhost = "127.0.0.1"\n'
        f'[room]\nname = "kitchen"\nkind = "shared"\naccount = "k-someone"\n'
        f'[core]\nurl = "ws://127.0.0.1:8765"\ndevice_id = "kitchen-sat"\ntoken_env = "T"\n'
        f'[stt]\nhost = "127.0.0.1"\nport = 10300\n'
        f'[tts]\nhost = "127.0.0.1"\nport = 10200\n'
        f'[people]\nprofiles = "{profiles}"\nunknown = "k-someone"\naccounts = {{ alex = "{ALEX_ACCT}" }}\n'
    )
    household = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:8080", "model": "local"},
        "ha": {"url": "http://127.0.0.1:8123", "token": "tok", "dry_run": True},
        "gateway": {"allow_voice_newcomers": True, "voice_newcomer_default_kind": household_kind,
                    "attested_adult_caps": "all"},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {ALEX_ACCT: {"person": "Alex", "ceiling": "adult"}},
        }],
    }
    draft = Draft(household=household, satellites={"kitchen-sat": sat_toml}, labels={"satellites": {"kitchen-sat": {"name": "Kitchen"}}})

    class _Ws:
        def current(self) -> Any:
            return type("Snap", (), {"draft": draft, "cfg": parse_config(household)})()

        def config(self) -> Any:
            return parse_config(household)

    ws = _Ws()
    live = RealLive(ws, core=("127.0.0.1", 8765))  # type: ignore[arg-type]
    ctx = type("Ctx", (), {"ws": ws, "live": live})()
    listing = people_list(ctx, {})  # type: ignore[arg-type]
    robin_row = next(p for p in listing["people"] if p["name"] == "Robin")
    assert (robin_row["role"], robin_row["roles"], [w["role"] for w in robin_row["where"]]) == (household_kind, [household_kind], [household_kind])
    assert (robin_row["most"], robin_row["limited_from"]) == (household_kind, "" if household_kind == "adult" else "adult")
    rights = {r["right"]: r for r in robin_row["rights"]}
    assert rights["DEVICE_CONTROL"]["setting"] is (Cap.DEVICE_CONTROL in caps_for("all", household_kind))
    assert rights["DEVICE_CONTROL"]["allowed"] is lights
    for high in ("LOCKS", "PURCHASES", "READ_PRIVATE_MEMORY", "HOSTED_AUDIO"):
        assert rights[high]["allowed"] is False and rights[high]["answer"] == "no"
    js_text = Path("apps/household-admin/src/household_admin/static/screens/people.js").read_text(encoding="utf-8")
    assert "keeps voice-introduced accounts restricted" not in js_text


def test_repeat_identify_always_replies_with_speaker_state(tmp_path: Path) -> None:
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=Role.ADULT)
    core, devices, light_calls = _make_core(
        tmp_path,
        gateway_overrides={"allow_voice_newcomers": True, "identify_min_score": 0.7},
    )
    llm = _LightLLM()
    core._local_llm = llm  # type: ignore[assignment]
    core._hosted_llm = None
    cb, picker, sess = _build_satellite_brain(
        tmp_path, core, devices, profiles, reidentify_min_score=0.6, turn_timeout_s=5.0,
    )

    async def run() -> None:
        try:
            acct = await picker.pick(b"")
            access_adult = access_for(Tier.ADULT, None)
            access_adult = type(access_adult)(**{**access_adult.__dict__, "person": acct})
            reply1 = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "Light result:" in reply1 and len(light_calls) == 1

            # Repeat identify with the same role on an already-identified slot: GatewayRegistry.identify()
            # returns None, yet brain.py MUST still reply with speaker.state so the client does not time out.
            client = cb._clients[ROBIN_ACCT]
            ok = await client._identify(score=0.9, method="voice", timeout_s=0.5, introduced_role="adult")
            assert ok is True

            # After a refused lowering at score=0.65 (< identify_min_score=0.7), the slot is already
            # lowered to child while still identified; a follow-up identify with child at score=0.9 must
            # also receive speaker.state immediately rather than hanging for turn_timeout_s.
            _write_profiles(profiles, robin_role=Role.CHILD)
            await picker.pick(b"")
            reply2 = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.65, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply2
            assert reply2 != SPOKEN_ERRORS["core_down"]
            ok_child = await client._identify(score=0.9, method="voice", timeout_s=0.5, introduced_role="child")
            assert ok_child is True
            state = next(iter(core._sessions.values()))
            assert state.gateway is not None
            assert state.gateway.view_for(ROBIN_ACCT).ceiling == "child"
            assert len(sess.sockets) == 1
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())


def test_demoted_account_forwards_role_lowerings_without_dropping_turn(tmp_path: Path) -> None:
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=Role.ADULT)
    core, devices, light_calls = _make_core(
        tmp_path,
        gateway_overrides={
            "allow_voice_newcomers": True,
            "demote_below": 0.15,
            "demote_after_consecutive": 1,
            "identify_min_score": 0.7,
        },
    )
    llm = _LightLLM()
    core._local_llm = llm  # type: ignore[assignment]
    core._hosted_llm = None
    cb, picker, sess = _build_satellite_brain(
        tmp_path, core, devices, profiles, reidentify_min_score=0.6, turn_timeout_s=5.0,
    )

    async def run() -> None:
        try:
            acct = await picker.pick(b"")
            access_adult = access_for(Tier.ADULT, None)
            access_adult = type(access_adult)(**{**access_adult.__dict__, "person": acct})
            reply1 = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "Light result:" in reply1 and len(light_calls) == 1
            ws = sess.sockets[0]
            state = next(iter(core._sessions.values()))
            assert state.gateway is not None
            assert state.gateway.view_for(ROBIN_ACCT).ceiling == "adult"

            # Demote the account via a bad turn check (score < demote_below).
            reply_dem = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.05, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply_dem and len(light_calls) == 1
            client = cb._clients[ROBIN_ACCT]
            assert client._demoted is True

            # Lower adult -> teen while demoted with weak voice: must reach core and must not drop the turn.
            _write_profiles(profiles, robin_role=Role.TEEN)
            await picker.pick(b"")
            reply_teen = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.2, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert reply_teen not in SPOKEN_ERRORS.values()
            assert "cannot control lights" in reply_teen
            assert state.gateway.view_for(ROBIN_ACCT).ceiling == "unknown"
            assert state.gateway._slots[ROBIN_ACCT].ceiling == "teen"

            # Lower teen -> child while still demoted with weak voice: slot must become child (not stay teen).
            _write_profiles(profiles, robin_role=Role.CHILD)
            await picker.pick(b"")
            reply_child = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.2, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert reply_child not in SPOKEN_ERRORS.values()
            assert "cannot control lights" in reply_child
            assert state.gateway._slots[ROBIN_ACCT].ceiling == "child"

            # Remove introduction record while still demoted with weak voice: slot must become unknown.
            _write_profiles(profiles, robin_role=None)
            await picker.pick(b"")
            reply_gone = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.2, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert reply_gone not in SPOKEN_ERRORS.values()
            assert "cannot control lights" in reply_gone
            assert state.gateway._slots[ROBIN_ACCT].ceiling == "unknown"

            # Reauthenticating now stays unknown (never regains teen/adult).
            reply_reauth = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply_reauth and len(light_calls) == 1
            assert state.gateway.view_for(ROBIN_ACCT).ceiling == "unknown"

            ident_frames = [f for f in ws.sent_frames if f.get("type") == "speaker.identify"]
            assert [f.get("introduced_role") for f in ident_frames] == ["adult", "teen", "child", None, None]
            assert [f.get("method") for f in ident_frames[1:4]] == ["account", "account", "account"]
            assert all(f.get("score") is None for f in ident_frames[1:4])
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())


def test_lowered_then_restored_before_accepted_identify_restores_role(tmp_path: Path) -> None:
    # Subcase A: non-demoted slot, identify_min_score=0.7 refuses score=0.65 after lowering to child.
    profiles_a = tmp_path / "a" / "voices.npz"
    profiles_a.parent.mkdir()
    _write_profiles(profiles_a, robin_role=Role.ADULT)
    core_a, devices_a, lights_a = _make_core(
        tmp_path / "a",
        gateway_overrides={"allow_voice_newcomers": True, "identify_min_score": 0.7},
    )
    llm_a = _LightLLM()
    core_a._local_llm = llm_a  # type: ignore[assignment]
    core_a._hosted_llm = None
    cb_a, picker_a, sess_a = _build_satellite_brain(
        tmp_path / "a", core_a, devices_a, profiles_a, reidentify_min_score=0.6, turn_timeout_s=5.0,
    )

    # Subcase B: demoted slot, weak voice lowers to child (refused), then restored to adult before reauth.
    profiles_b = tmp_path / "b" / "voices.npz"
    profiles_b.parent.mkdir()
    _write_profiles(profiles_b, robin_role=Role.ADULT)
    core_b, devices_b, lights_b = _make_core(
        tmp_path / "b",
        gateway_overrides={
            "allow_voice_newcomers": True,
            "demote_below": 0.15,
            "demote_after_consecutive": 1,
            "identify_min_score": 0.7,
        },
    )
    llm_b = _LightLLM()
    core_b._local_llm = llm_b  # type: ignore[assignment]
    core_b._hosted_llm = None
    cb_b, picker_b, sess_b = _build_satellite_brain(
        tmp_path / "b", core_b, devices_b, profiles_b, reidentify_min_score=0.6, turn_timeout_s=5.0,
    )

    async def run() -> None:
        try:
            acct_a = await picker_a.pick(b"")
            access_adult = access_for(Tier.ADULT, None)
            access_adult = type(access_adult)(**{**access_adult.__dict__, "person": acct_a})
            reply1 = await cb_a.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker_a.known_by, turn_source="wake",
            )
            assert "Light result:" in reply1 and len(lights_a) == 1
            state_a = next(iter(core_a._sessions.values()))
            assert state_a.gateway is not None

            # Lower to child and send score=0.65 (refused by identify_min_score=0.7, lowers core grant to child).
            _write_profiles(profiles_a, robin_role=Role.CHILD)
            await picker_a.pick(b"")
            reply2 = await cb_a.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.65, mixed=False),
                known_by=picker_a.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply2 and len(lights_a) == 1
            assert state_a.gateway.view_for(ROBIN_ACCT).ceiling == "child"

            # Restore to adult BEFORE any accepted identify -> next turn MUST re-attest adult.
            _write_profiles(profiles_a, robin_role=Role.ADULT)
            await picker_a.pick(b"")
            reply3 = await cb_a.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker_a.known_by, turn_source="wake",
            )
            assert "Light result:" in reply3 and len(lights_a) == 2
            assert state_a.gateway.view_for(ROBIN_ACCT).ceiling == "adult"
            roles_a = [f.get("introduced_role") for f in sess_a.sockets[0].sent_frames if f.get("type") == "speaker.identify"]
            assert roles_a == ["adult", "child", "adult"]

            # Subcase B: demote, lower to child on weak voice, restore to adult, then strong voice reauth.
            acct_b = await picker_b.pick(b"")
            access_b = access_for(Tier.ADULT, None)
            access_b = type(access_b)(**{**access_b.__dict__, "person": acct_b})
            assert "Light result:" in await cb_b.reply(
                "Turn on the office light", [], access_b,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker_b.known_by, turn_source="wake",
            )
            state_b = next(iter(core_b._sessions.values()))
            assert state_b.gateway is not None
            await cb_b.reply(
                "Turn on the office light", [], access_b,
                check=TurnCheck(pcm=b"", score=0.05, mixed=False),
                known_by=picker_b.known_by, turn_source="wake",
            )
            _write_profiles(profiles_b, robin_role=Role.CHILD)
            await picker_b.pick(b"")
            reply_b_low = await cb_b.reply(
                "Turn on the office light", [], access_b,
                check=TurnCheck(pcm=b"", score=0.2, mixed=False),
                known_by=picker_b.known_by, turn_source="wake",
            )
            assert reply_b_low not in SPOKEN_ERRORS.values()
            assert state_b.gateway._slots[ROBIN_ACCT].ceiling == "child"

            _write_profiles(profiles_b, robin_role=Role.ADULT)
            await picker_b.pick(b"")
            reply_b_restored = await cb_b.reply(
                "Turn on the office light", [], access_b,
                check=TurnCheck(pcm=b"", score=0.9, mixed=False),
                known_by=picker_b.known_by, turn_source="wake",
            )
            assert "Light result:" in reply_b_restored and len(lights_b) == 2
            assert state_b.gateway.view_for(ROBIN_ACCT).ceiling == "adult"
            roles_b = [f.get("introduced_role") for f in sess_b.sockets[0].sent_frames if f.get("type") == "speaker.identify"]
            assert roles_b == ["adult", "child", "adult"]
        finally:
            await cb_a.close()
            await core_a.shutdown()
            await cb_b.close()
            await core_b.shutdown()

    asyncio.run(run())


def test_people_children_caps_attested_role_and_set_voice_kind(tmp_path: Path) -> None:
    import pytest
    from household_admin.store import Refused

    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=Role.ADULT)
    people = People(
        profiles,
        "campplus",
        {"alex": ALEX_ACCT},
        "k-someone",
        0.4,
        0.05,
        180.0,
        newcomers={"robin": "k-robin"},
        children=("robin",),
    )
    core, devices, light_calls = _make_core(tmp_path)
    llm = _LightLLM()
    core._local_llm = llm  # type: ignore[assignment]
    core._hosted_llm = None
    cb, picker, sess = _build_satellite_brain(tmp_path, core, devices, profiles, people=people)

    # Also verify CallAccountPicker obeys [people] children for attested role.
    call_picker = CallAccountPicker(_FakeVoiceInner(), people, unknown_ceiling=Tier.RESTRICTED)  # type: ignore[arg-type]

    async def run() -> None:
        try:
            acct = await picker.pick(b"")
            assert acct == ROBIN_ACCT
            assert voice_ceiling(people, Tier.RESTRICTED, ROBIN_ACCT, picker._roles, recognized=True, introduced=picker._introduced) is Tier.RESTRICTED
            assert picker.introduced_role_for(ROBIN_ACCT) == "child"
            await call_picker.pick(b"")
            assert call_picker.introduced_role_for(ROBIN_ACCT) == "child"

            access_adult = access_for(Tier.ADULT, None)
            access_adult = type(access_adult)(**{**access_adult.__dict__, "person": acct})
            reply = await cb.reply(
                "Turn on the office light", [], access_adult,
                check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                known_by=picker.known_by, turn_source="wake",
            )
            assert "cannot control lights" in reply
            assert light_calls == []
            ident_frames = [f for f in sess.sockets[0].sent_frames if f.get("type") == "speaker.identify"]
            assert len(ident_frames) == 1 and ident_frames[0]["introduced_role"] == "child"
            state = next(iter(core._sessions.values()))
            assert state.gateway is not None
            assert state.gateway.view_for(ROBIN_ACCT).ceiling == "child"
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())

    # Admin API: introduced_voices, people.list, and people.set_voice_kind all enforce [people] children.
    sat_toml = (
        f'[device]\nhost = "127.0.0.1"\n'
        f'[room]\nname = "kitchen"\nkind = "shared"\naccount = "k-someone"\n'
        f'[core]\nurl = "ws://127.0.0.1:8765"\ndevice_id = "kitchen-sat"\ntoken_env = "T"\n'
        f'[stt]\nhost = "127.0.0.1"\nport = 10300\n'
        f'[tts]\nhost = "127.0.0.1"\nport = 10200\n'
        f'[people]\nprofiles = "{profiles}"\nunknown = "k-someone"\n'
        f'accounts = {{ alex = "{ALEX_ACCT}" }}\n'
        f'newcomers = {{ robin = "k-robin" }}\n'
        f'children = ["robin"]\n'
    )
    household = {
        "version": 1,
        "state_dir": str(tmp_path / "admin-state"),
        "llm": {"url": "http://127.0.0.1:8080", "model": "local"},
        "ha": {"url": "http://127.0.0.1:8123", "token": "tok", "dry_run": True},
        "gateway": {"allow_voice_newcomers": True},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {ALEX_ACCT: {"person": "Alex", "ceiling": "adult"}},
        }],
    }
    draft = Draft(household=household, satellites={"kitchen-sat": sat_toml}, labels={"satellites": {"kitchen-sat": {"name": "Kitchen"}}})

    class _Ws:
        def current(self) -> Any:
            return type("Snap", (), {"draft": draft, "cfg": parse_config(household)})()

        def config(self) -> Any:
            return parse_config(household)

    ws = _Ws()
    live = RealLive(ws, core=("127.0.0.1", 8765))  # type: ignore[arg-type]
    ctx = type("Ctx", (), {"ws": ws, "live": live})()
    assert live.introduced_voices()["kitchen-sat"]["robin"]["role"] == "child"
    listing = people_list(ctx, {})  # type: ignore[arg-type]
    robin_row = next(p for p in listing["people"] if p["name"] == "Robin")
    rights = {r["right"]: r for r in robin_row["rights"]}
    assert robin_row["role"] == "child"
    assert rights["DEVICE_CONTROL"]["allowed"] is False and rights["DEVICE_CONTROL"]["answer"] == "no"

    with pytest.raises(Refused, match="child"):
        live.set_voice_kind("kitchen-sat", "robin", "adult")
    assert ProfileStore.load(profiles).roles["robin"] is Role.ADULT
    with pytest.raises(Refused, match="child"):
        live.set_voice_kind("kitchen-sat", "robin", "teen")
    assert ProfileStore.load(profiles).roles["robin"] is Role.ADULT
    live.set_voice_kind("kitchen-sat", "robin", "child")
    assert ProfileStore.load(profiles).roles["robin"] is Role.CHILD


@pytest.mark.parametrize(
    "household_kind, saved, counts_as",
    [("child", Role.ADULT, "child"), ("teen", Role.ADULT, "teen"), ("adult", Role.CHILD, "child"), ("adult", Role.ADULT, "adult")],
)
def test_the_household_newcomer_kind_takes_effect_and_the_more_protective_wins(
    tmp_path: Path, household_kind: str, saved: Role, counts_as: str,
) -> None:
    profiles = tmp_path / "voices.npz"
    _write_profiles(profiles, robin_role=saved)
    core, devices, _ = _make_core(tmp_path, gateway_overrides={"voice_newcomer_default_kind": household_kind})
    core._local_llm = _LightLLM()  # type: ignore[assignment]
    core._hosted_llm = None
    cb, picker, sess = _build_satellite_brain(tmp_path, core, devices, profiles)

    async def run() -> None:
        try:
            acct = await picker.pick(b"")
            access = access_for(picker.ceiling, None)
            access = type(access)(**{**access.__dict__, "person": acct})
            await cb.reply("Turn on the office light", [], access, check=TurnCheck(pcm=b"", score=0.92, mixed=False),
                           known_by=picker.known_by, turn_source="wake")
            sent = [f for f in sess.sockets[0].sent_frames if f.get("type") == "speaker.identify"]
            assert [f["introduced_role"] for f in sent] == [saved.value]  # the satellite says what it saved
            state = next(iter(core._sessions.values()))
            assert state.gateway is not None
            view = state.gateway.view_for(ROBIN_ACCT)
            assert view.ceiling == counts_as
            assert view.caps == caps_for("all_but_high_harm", counts_as) & ~HIGH_HARM
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("household_kind, role, saved", [("child", "adult", False), ("teen", "adult", False), ("teen", "child", True), ("adult", "adult", True)])
def test_the_admin_refuses_to_save_a_kind_the_household_setting_would_not_give(
    tmp_path: Path, household_kind: str, role: str, saved: bool,
) -> None:
    from household_admin.operations.people import set_voice_kind
    from household_admin.store import Refused

    cfg = parse_config({"version": 1, "state_dir": str(tmp_path / "state"), "llm": {"url": "http://127.0.0.1:8080", "model": "local"},
                        "ha": {"url": "http://127.0.0.1:8123", "token": "tok", "dry_run": True},
                        "devices": [], "gateway": {"voice_newcomer_default_kind": household_kind}})
    calls: list[tuple[str, str, str]] = []
    draft = Draft(household={"devices": [{"device_id": "kitchen-sat"}]}, satellites={"kitchen-sat": ""}, labels={"satellites": {"kitchen-sat": {"name": "Kitchen"}}})
    ws = SimpleNamespace(current=lambda: SimpleNamespace(draft=draft), config=lambda: cfg, note_change=lambda *a, **k: None)
    ctx = SimpleNamespace(ws=ws, live=SimpleNamespace(set_voice_kind=lambda *a: calls.append(a)), caller=SimpleNamespace(name="owner"))
    args = {"satellite": "kitchen-sat", "voice": "robin", "role": role}
    if saved:
        set_voice_kind(ctx, args)  # type: ignore[arg-type]
    else:
        with pytest.raises(Refused, match=f"count as {household_kind} at most"):
            set_voice_kind(ctx, args)  # type: ignore[arg-type]
    assert calls == ([("kitchen-sat", "robin", role)] if saved else [])
