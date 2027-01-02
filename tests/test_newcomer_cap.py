"""The household's ``voice_newcomer_default_kind`` reaches the satellite, which decides and speaks by it."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest
from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, TurnSource
from onmysayso_client import people as people_module
from onmysayso_client.people import People, build_people_wiring, load_picker
from onmysayso_client.settings import CoreConfig
from onmysayso_protocol import messages as m
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES
from onmysayso_voice.speakerid.picker import KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, Tier, changing
from onmysayso_voice.transport import Speaker
from web_client.devices import Device, digest
from web_client.server import Connection, RefusedLogins

from tests.test_meet_new_person import ALEX, ROBIN, SAM, WORDS, YES, _Brain, _embed, _pcm, _Rig
from tests.test_newcomer_attestation import ALEX_ACCT, TOKEN, _build_satellite_brain, _InProcessSession, _make_core


class _HelloSocket:
    """Enough of a client WebSocket to answer the handshake and the identification."""

    closed = False
    _response = SimpleNamespace(history=(), connection=SimpleNamespace(transport=SimpleNamespace(
        get_extra_info=lambda key: ("127.0.0.1", 1234) if key == "peername" else None)))

    def __init__(self, hello_ok: str) -> None:
        self._frames = [hello_ok, m.encode(m.SpeakerState(account="k-alex", state="identified", reason="identified"))]

    async def send_str(self, _data: str) -> None:
        pass

    async def receive(self) -> SimpleNamespace:
        if self._frames:
            return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=self._frames.pop(0))
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    def __aiter__(self) -> "_HelloSocket":
        return self

    async def __anext__(self) -> SimpleNamespace:
        return await self.receive()

    async def close(self) -> None:
        self.closed = True


class _HelloSession:
    def __init__(self, hello_ok: str) -> None:
        self._hello_ok = hello_ok

    async def ws_connect(self, *_args: object, **_kwargs: object) -> _HelloSocket:
        return _HelloSocket(self._hello_ok)

    async def close(self) -> None:
        pass


class _CapBrain(_Brain):
    def __init__(self, most: str | None, *, manage: bool = True) -> None:
        super().__init__(voice_newcomers_can_manage=manage)
        self.voice_newcomer_most = most


@pytest.mark.parametrize("most, said, choice", [("child", "a child", None), ("teen", "a teen", "a child")])
def test_with_the_real_core_a_capped_newcomer_is_told_and_may_not_manage(
    tmp_path: Path, most: str, said: str, choice: str | None,
) -> None:
    core, devices, _ = _make_core(tmp_path, gateway_overrides={
        "allow_voice_newcomers": True, "voice_newcomer_default_kind": most, "voice_newcomers_can_manage": True})
    cb, _, _ = _build_satellite_brain(tmp_path, core, devices, tmp_path / "unused.npz")
    (tmp_path / "rig").mkdir()
    rig = _Rig(tmp_path / "rig", brain=cb)  # type: ignore[arg-type]

    async def run() -> None:
        try:
            announced = (await rig.enroll_new("Robin", ROBIN))[-1]
            assert f"I'm treating Robin as {said}" in announced
            assert "most the settings here allow" in announced and "an adult" not in announced
            if choice is None:
                assert "change that to" not in announced
            else:
                assert f"Say change that to {choice} if" in announced
            refused = f"count as {said} at most here"
            assert refused in await rig.say(ALEX, "Change Robin to an adult.")
            assert refused in await rig.say(ROBIN, "Meet Sam.")
            assert refused in await rig.say(ROBIN, "Forget Robin.")
            store = ProfileStore.load(rig.profiles)
            assert "sam" not in store.roles
            assert store.roles["robin"] is Role.ADULT  # the saved kind stays, so a household that raises the limit gets it back
        finally:
            await cb.close()
            await core.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("most", ["child", "teen"])
def test_a_limit_lowered_while_confirming_stops_the_change(tmp_path: Path, most: str) -> None:
    brain = _CapBrain("adult")
    rig = _Rig(tmp_path, brain=brain, change_kind_s=0)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        with changing(rig.profiles) as store:
            store.roles["robin"] = Role.CHILD
        assert "needs confirmation" in await rig.say(ALEX, "Change Robin to an adult.")
        brain.voice_newcomer_most = most
        assert "at most here" in await rig.say(ALEX, "Yes, change Robin to an adult.")
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD

    asyncio.run(run())


def test_a_change_within_the_limit_is_made(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, brain=_CapBrain("teen"))

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        assert "treating Robin as a child now" in await rig.say(ALEX, "Change Robin to a child.")
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD

    asyncio.run(run())


@pytest.mark.parametrize("most, may", [("child", Tier.RESTRICTED), ("teen", Tier.TEEN), ("adult", Tier.ADULT), (None, Tier.ADULT)])
def test_both_ceiling_pickers_limit_the_introduced_and_nobody_else(tmp_path: Path, most: str | None, may: Tier) -> None:
    rig = _Rig(tmp_path)
    asyncio.run(rig.enroll_new("Robin", ROBIN))
    store = ProfileStore.load(rig.profiles)
    robin = store.introduced["robin"].account
    people = People(rig.profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
    role = None if most is None else Role(most)

    class _Inner:
        def __init__(self, account: str) -> None:
            self.account, self.known_by = account, KnownBy("voice")

        async def pick(self, pcm: bytes) -> str:
            return self.account

    async def run() -> None:
        for account, expected in ((robin, may), ("k-alex", Tier.ADULT)):
            shared = CeilingPicker(_Inner(account), people, private=False, unknown_ceiling=Tier.RESTRICTED,
                                   turn_source=lambda: TurnSource.WAKE, newcomer_most=lambda: role)
            call = CallAccountPicker(_Inner(account), people, unknown_ceiling=Tier.RESTRICTED, newcomer_most=lambda: role)
            for picker in (shared, call):
                await picker.pick(b"")
                assert picker.ceiling is expected

    asyncio.run(run())


@pytest.mark.parametrize("most, kept", [(None, True), (Role.CHILD, False), (Role.TEEN, False)])
def test_a_capped_newcomer_sounding_close_ends_an_adults_session(tmp_path: Path, most: Role | None, kept: bool) -> None:
    store = ProfileStore()
    for name, level in (("alex", ALEX), ("robin", ROBIN)):
        store.enroll(name, Role.ADULT, [_embed(_pcm_floats(level))])
    store.mark_introduced("robin", by="alex", day="2026-12-31", at=0.0)
    picker = VoicePicker(_embed, store, {"alex": "k-alex", "robin": "voice-robin-a1b2c3d4"}, "k-someone",
                         policy=Policy(threshold=0.4, margin=0.05), newcomer_most=lambda: most, close_call_ends=True)

    async def run() -> None:
        assert await picker.pick(_pcm(ALEX)) == "k-alex"
        # too short to be recognized, and as like Robin as Alex
        account = await picker.pick(_pcm((ALEX + ROBIN) / 2, 0.8))
        assert (account == "k-alex") is kept

    asyncio.run(run())


@pytest.mark.parametrize("most", ["child", "teen"])
def test_an_introducer_capped_during_an_introduction_cannot_confirm_it(tmp_path: Path, most: str) -> None:
    brain = _CapBrain("adult")
    rig = _Rig(tmp_path, brain=brain)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        await rig.say(ROBIN, "Meet Sam.")
        await rig.say(SAM, YES)
        brain.voice_newcomer_most = most
        for _ in range(4):
            if "about to remember" in await rig.say(SAM, WORDS):
                break
        assert "need Robin to confirm" in await rig.say(ROBIN, "Yes, that was Sam.")
        assert "sam" not in ProfileStore.load(rig.profiles).roles

    asyncio.run(run())


@pytest.mark.parametrize("most, may_relearn", [("child", False), ("teen", True)])
def test_a_newcomer_counted_as_a_child_is_treated_as_one(tmp_path: Path, most: str, may_relearn: bool) -> None:
    brain = _CapBrain("adult")
    rig = _Rig(tmp_path, brain=brain)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        brain.voice_newcomer_most = most
        reply = await rig.say(ROBIN, "Could you please learn my voice better?")
        assert ("Gladly, Robin" in reply) is may_relearn

    asyncio.run(run())


def test_a_kept_kind_is_named_as_it_counts_now(tmp_path: Path) -> None:
    brain = _CapBrain("adult")
    rig = _Rig(tmp_path, brain=brain, change_kind_s=0)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        with changing(rig.profiles) as store:
            store.roles["robin"] = Role.TEEN
        await rig.say(ALEX, "Change Robin to an adult.")
        brain.voice_newcomer_most = "child"
        assert "kept Robin as a child" in await rig.say(ALEX, "No.")

    asyncio.run(run())


@pytest.mark.parametrize("call", [False, True])
def test_the_satellites_own_wiring_passes_the_limit_to_its_pickers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: bool,
) -> None:
    rig = _Rig(tmp_path)
    asyncio.run(rig.enroll_new("Robin", ROBIN))
    robin = ProfileStore.load(rig.profiles).introduced["robin"].account
    people = People(rig.profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
    monkeypatch.setattr(people_module, "_embedder", lambda _model: _embed)
    brain = _CapBrain("child")
    picker, _ = build_people_wiring(people, brain, private=False, unknown_ceiling=Tier.RESTRICTED,  # type: ignore[arg-type]
                                 default_account_fallback=call, turn_source=lambda: TurnSource.WAKE)

    async def run() -> None:
        assert await picker.pick(_pcm(ROBIN)) == robin
        assert picker.ceiling is Tier.RESTRICTED

    asyncio.run(run())
    saved = load_picker(people, brain)  # type: ignore[arg-type]
    assert saved._picker is not None  # pyright: ignore[reportPrivateUsage]
    assert saved._picker._roles()["robin"] is Role.CHILD  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("call", [False, True])
def test_before_the_core_has_answered_a_newcomer_counts_as_a_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: bool,
) -> None:
    rig = _Rig(tmp_path)
    asyncio.run(rig.enroll_new("Robin", ROBIN))
    robin = ProfileStore.load(rig.profiles).introduced["robin"].account
    people = People(rig.profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
    monkeypatch.setattr(people_module, "_embedder", lambda _model: _embed)
    brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "sat", "T"), "t" * 32, room="kitchen")  # never connected
    picker, _ = build_people_wiring(people, brain, private=False, unknown_ceiling=Tier.RESTRICTED,
                                    default_account_fallback=call, turn_source=lambda: TurnSource.WAKE)

    async def run() -> None:
        assert await picker.pick(_pcm(ROBIN)) == robin
        assert picker.ceiling is Tier.RESTRICTED
        assert await picker.pick(_pcm(ALEX)) == "k-alex"
        assert picker.ceiling is Tier.ADULT

    asyncio.run(run())


@pytest.mark.parametrize("most, reachable, may", [("adult", True, Tier.ADULT), ("teen", True, Tier.TEEN), ("adult", False, Tier.RESTRICTED)])
def test_a_call_learns_the_limit_before_it_judges_the_first_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, most: str, reachable: bool, may: Tier,
) -> None:
    rig = _Rig(tmp_path)
    asyncio.run(rig.enroll_new("Robin", ROBIN))
    robin = ProfileStore.load(rig.profiles).introduced["robin"].account
    people = People(rig.profiles, "campplus", {"alex": ALEX_ACCT}, "k-someone", 0.4, 0.05, 180.0)
    monkeypatch.setattr(people_module, "_embedder", lambda _model: _embed)
    core, devices, _ = _make_core(tmp_path, gateway_overrides={"allow_voice_newcomers": True, "voice_newcomer_default_kind": most})
    session = _InProcessSession(core, devices)
    connects: list[str] = []
    connect = session.ws_connect

    async def ws_connect(url: str, **kwargs: object) -> object:
        connects.append(url)
        if not reachable:
            raise OSError("no route to the core")
        return await connect(url, **kwargs)

    session.ws_connect = ws_connect  # type: ignore[method-assign]
    brain = CoreBrain(CoreConfig("ws://127.0.0.1:8765/ws", "kitchen", "SAT_TOKEN"), TOKEN, room="kitchen", session=session)  # type: ignore[arg-type]
    picker, _ = build_people_wiring(people, brain, private=False, unknown_ceiling=Tier.RESTRICTED, default_account_fallback=True)
    caller = Speaker(ALEX_ACCT, Tier.ADULT)

    async def run() -> None:
        try:
            for _ in range(2):
                assert await picker.pick(_pcm(ROBIN), default_speaker=caller) == robin
                assert picker.ceiling is may
            assert len(connects) == (1 if reachable else 2)  # asked once; again only while nobody has answered
        finally:
            await brain.close()
            await core.shutdown()

    asyncio.run(run())


def _pcm_floats(level: float) -> np.ndarray:
    return np.frombuffer(_pcm(level), "<i2") / 32768


def _client_after(features: list[str]) -> tuple[CoreBrain, SimpleNamespace]:
    hello_ok = m.encode(m.HelloOk(protocol=1, session="s-1", mode="normal", guest=False, child=False,
                                  limits={}, features=["speaker_attestation", *features]))
    cb = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "sat", "T"), "t" * 32, room="kitchen")
    client = cb._client_for("k-alex")
    client._get_session = lambda: _HelloSession(hello_ok)  # type: ignore[assignment]
    return cb, client  # type: ignore[return-value]


@pytest.mark.parametrize("features, most, manage", [
    (["voice_newcomers_child_manage"], "child", True),
    (["voice_newcomers_teen"], "teen", False),
    (["voice_newcomers_adult_manage"], "adult", True),
    (["voice_newcomers_can_manage"], None, False),  # an older core: it does not say what they count as
    ([], None, False),
])
def test_the_satellite_reads_the_limit_and_an_older_core_loosens_nothing(features: list[str], most: str | None, manage: bool) -> None:
    async def run() -> None:
        cb, client = _client_after(features)
        for held in (cb, client):  # left from an earlier connection
            held.voice_newcomer_most, held.voice_newcomers_can_manage = "adult", True
        await client.ensure_connected()  # type: ignore[attr-defined]
        assert (cb.voice_newcomer_most, cb.voice_newcomers_can_manage) == (most, manage)
        await client.close()  # type: ignore[attr-defined]

    asyncio.run(run())


def test_every_feature_at_once_still_fits_hello_ok() -> None:
    token = "t" * 32
    device = Device(device_id="sat", token_sha256=digest(token), gateway=True)
    incoming = [json.dumps({"type": "hello", "protocol": 1, "device_id": "sat", "token": token,
                            "client_kind": "satellite", "capabilities": {"audio_out": []}})]
    sent: list[str] = []

    async def receive() -> dict[str, str]:
        return {"type": "websocket.receive", "text": incoming.pop(0)}

    async def send(message: dict[str, str]) -> None:
        sent.append(message["text"])

    brain = SimpleNamespace(
        saves_requests=True, announce_ha_only=True, voice_newcomers_can_manage=True, voice_newcomer_default_kind="child",
        router_features=("router_hosted", "router_local", *(f"router_{g}" for g in BUILTIN_ROUTE_NAMES)),
        smoke_router_feature=lambda: None,
    )
    cfg = SimpleNamespace(brain=brain, limits={"max_text_chars": 1000, "max_text_frame_bytes": 4096,
                          "max_audio_frame_bytes": 4096, "max_turn_audio_s": 30, "max_control_per_s": 100,
                          "max_audio_bytes_per_s": 100_000}, version=None, hello_timeout_s=5.0,
                          devices={"sat": device}, clock=lambda: 1.0)
    conn = Connection(cfg, receive, send, peer="127.0.0.1", encrypted=True, has_origin=False,  # type: ignore[arg-type]
                      refused=RefusedLogins(cfg.clock, cfg.devices))
    asyncio.run(conn.handshake())
    decoded = m.parse_server(sent[-1])
    assert isinstance(decoded, m.HelloOk) and "voice_newcomers_child_manage" in (decoded.features or [])
    assert f"router_{BUILTIN_ROUTE_NAMES[-1]}" in (decoded.features or [])
