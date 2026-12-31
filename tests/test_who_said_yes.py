"""Tests for 'who said yes' (round 2):
1. One rule (``voice_is_assumed``): high-harm rights and the yes to an open confirmation
   require ``how == "voice"`` or ``how == "session"`` with ``alike is True``. Typed text
   (``None``) and channels with nobody saved (``how == "none", why == "nobody_saved"``)
   stay as today. Malformed wire blocks fail closed.
2. Real core turns for a lock, an ask-first tool server, and an un-gated media room offer.
3. Introducing a new adult accepts the introducer's normal certain voice (not KNOWN_WELL),
   accepts a too-short yes when the last clear turn in the introduction was the introducer's
   and it is not more like somebody else (otherwise asks once), passes non-yes/no talk through
   without counting failed tries, expires on ``EXPIRES_S``, and asks after a cut save.
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from onmysayso_client.core_brain import _CoreClient
from onmysayso_client.settings import CoreConfig
from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, TurnSource
from onmysayso_client.people import People
from onmysayso_protocol import messages as m
from onmysayso_tools.ha import Device
from onmysayso_tools.home import HOME_TOOL, HomeTool
from onmysayso_tools.outcome import Failed
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap, DeviceProfile, TurnAccess
from onmysayso_voice.speakerid.introduce import (
    _NEEDS_INTRODUCER_CONFIRM,
    EXPIRES_S,
    Introductions,
    _InFlightLearn,
    _Meeting,
)
from onmysayso_voice.speakerid.picker import KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, Tier, VoiceChannel
from onmysayso_voice.transport import Speaker

_CORE = str(Path(__file__).resolve().parents[1] / "core-py")
if _CORE not in sys.path:
    sys.path.append(_CORE)

from household.authority import dispatch_tool  # noqa: E402
from household.brain import HouseholdBrain, _carried_confirm_assumed  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.confirm import ASSUMED_GAVE_UP, ASSUMED_REFUSAL, ConfirmOffer, ConfirmKey, read_answer  # noqa: E402
from household.decisions import CarriedYesFacts, CarriedYesOutcome, decide, unwrap_decision  # noqa: E402
from household.mcp_config import McpConfig, McpServerConfig, McpToolConfig, Users, Who  # noqa: E402
from household.mcp_tools import AskedChange, McpHub, TurnMcp  # noqa: E402
from household.policy import TurnDecision  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402

YES_LEARN = "Yes, you can learn my voice."
ALICE = "@alice:example.org"


def _sound(level: float, seconds: float = 8.0) -> bytes:
    return np.full(int(seconds * 16000), int(level * 3000), "<i2").tobytes()


def _embed(x: np.ndarray) -> np.ndarray:
    level = float(np.mean(x)) * 32768 / 3000
    if abs(level - 6.0) < 0.005:  # synthetic cosine 0.55 with kael (between threshold 0.4 and KNOWN_WELL 0.65)
        v = np.zeros(8)
        v[1], v[7] = 0.55, float(np.sqrt(1.0 - 0.55**2))
        return v
    if abs(level - 6.45) < 0.005:  # synthetic cosine 0.45 with kael
        v = np.zeros(8)
        v[1], v[7] = 0.45, float(np.sqrt(1.0 - 0.45**2))
        return v
    if abs(level - 6.62) < 0.005:  # synthetic cosine 0.62 with kael
        v = np.zeros(8)
        v[1], v[7] = 0.62, float(np.sqrt(1.0 - 0.62**2))
        return v
    if abs(level - 6.35) < 0.005:  # synthetic voice: 0.35 with kael (>= short_threshold 0.30) AND 0.85 with robin (level 3)
        v = np.zeros(8)
        v[1], v[3], v[7] = 0.35, 0.85, float(np.sqrt(1.0 - 0.35**2 - 0.85**2))
        return v
    if abs(level - 6.55) < 0.005:  # 0.55 with kael (passes normal voice check) AND 0.80 with robin (level 3)
        v = np.zeros(8)
        v[1], v[3], v[7] = 0.55, 0.80, float(np.sqrt(1.0 - 0.55**2 - 0.80**2))
        return v
    if abs(level - 6.30) < 0.005:  # 0.35 with kael AND 0.30 with robin (lead == 0.05 == AHEAD_MIN)
        v = np.zeros(8)
        v[1], v[3], v[7] = 0.35, 0.30, float(np.sqrt(1.0 - 0.35**2 - 0.30**2))
        return v
    if abs(level - 6.25) < 0.005:  # 0.25 with kael (< short_threshold 0.30) and 0.0 with others
        v = np.zeros(8)
        v[1], v[7] = 0.25, float(np.sqrt(1.0 - 0.25**2))
        return v
    if abs(level - 6.32) < 0.005:  # 0.35 with kael AND 0.32 with alex (saved voice, level 5) and 0.0 with robin
        v = np.zeros(8)
        v[1], v[5], v[7] = 0.35, 0.32, float(np.sqrt(1.0 - 0.35**2 - 0.32**2))
        return v
    if abs(level - 6.48) < 0.005:  # 0.45 with kael AND 0.38 with close-pair alex (lead 0.07 > AHEAD_MIN, < 2*margin)
        av5 = float(np.sqrt(1.0 - 0.99**2))
        c5 = (0.38 - 0.45 * 0.99) / av5
        v = np.zeros(8)
        v[1], v[5], v[7] = 0.45, c5, float(np.sqrt(1.0 - 0.45**2 - c5**2))
        return v
    low = max(0, min(6, int(level + 1e-3)))
    v = np.zeros(8)
    frac = max(0.0, min(1.0, level - low))
    v[low], v[low + 1] = 1 - frac, frac
    return v


@dataclass(frozen=True)
class _Access:
    person: str


class _Brain:
    accepts_stream = True
    accepts_known_by = True

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.seen_known: list[KnownBy | None] = []

    async def reply(self, text: str, history: list[dict[str, str]], access: Any, *, known_by: KnownBy | None = None, **kwargs: Any) -> str:
        self.asked.append(text)
        self.seen_known.append(known_by)
        return "from the core"


def _make_profiles(path: Path, *, include_kid: bool = True, include_alex: bool = False) -> None:
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)])
    if include_kid:
        store.enroll("kid", Role.CHILD, [_embed(np.frombuffer(_sound(2), "<i2") / 32768)])
    if include_alex:
        store.enroll("alex", Role.ADULT, [_embed(np.frombuffer(_sound(5), "<i2") / 32768)])
    store.save(path)


def _people(path: Path) -> People:
    return People(
        profiles=path,
        model="campplus",
        accounts={"kael": "k-kael", "kid": "k-kid"},
        newcomers={"robin": "k-robin", "pat": "k-pat"},
        unknown="k-someone",
        threshold=0.4,
        margin=0.05,
        keep_s=180.0,
        children=("kid",),
    )


def _adult_decision(*, assumed_high_harm: bool = False, dispatcher: PolicyDispatcher | None = None,
                    caps: Cap | None = None, reason: str = "gateway_attested") -> TurnDecision:
    c = caps if caps is not None else PROFILES["adult"]
    return TurnDecision(
        access=TurnAccess("adult", c, DeviceProfile.PERSONAL, "gateway_attested", "Kael", reason),
        mode="normal",
        person="Kael",
        dispatcher=dispatcher,
        assumed_high_harm=assumed_high_harm,
    )


# ------------------------------------------------------------------ In-process core harness


class _Conn:
    def __init__(self, room: str | None = "office") -> None:
        self.room = room
        self.sent: list[Any] = []

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)


class _ScriptLLM:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.calls: list[list[dict[str, Any]]] = []
        self.name = "script"

    def chat(self, messages: list[dict[str, Any]], tools: Any, **kwargs: Any) -> Any:
        self.calls.append(list(messages))
        yield from self._fn(messages, tools or [])


class _FakeNoul:
    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, state, questions
        return {"addressed": 0.9}, None, 1.0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, state, instructions
        return {k: (0.99 if k == "none" else 0.01) for k in options}, None, 1.0


class _FakeLockHA:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def exposed_devices(self, limit: int) -> list[Device]:
        return [Device("Front Door", "lock", "lock.front"), Device("Kitchen Light", "light", "light.kitchen")]

    def restricted_names(self) -> list[tuple[str, str]]:
        return [("Front Door", "lock")]

    def converse(self, request: str) -> str:
        self.calls.append(request)
        return "Unlocked the Front Door."

    def state(self, entity_id: str) -> dict[str, Any]:
        return {"entity_id": entity_id, "state": "locked", "attributes": {}}


def _core_brain(tmp_path: Path, llm_fn: Any, *, mcp_hub: McpHub | None = None) -> tuple[HouseholdBrain, _FakeLockHA, Any, _Conn]:
    tok_sha = "a" * 64
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:9998", "token": "ha-tok", "dry_run": False},
        "devices": [{
            "device_id": "sat-1",
            "token_sha256": tok_sha,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                ALICE: {"person": "Alice", "ceiling": "adult", "caps": "all"},
            },
        }],
    }
    cfg = parse_config(raw)
    brain = HouseholdBrain(cfg, decision_client=_FakeNoul())
    ha = _FakeLockHA()
    brain._ha = ha
    brain._home = HomeTool(ha)  # type: ignore[arg-type]
    brain._home.refresh()
    brain._local_llm = _ScriptLLM(llm_fn)
    brain._hosted_llm = None
    if mcp_hub is not None:
        brain._mcp = mcp_hub
    dev = cfg.web_devices()["sat-1"]
    conn = _Conn("office")
    return brain, ha, dev, conn


async def _core_say(brain: HouseholdBrain, dev: Any, conn: _Conn, turn_id: str, text: str,
                    *, voice: m.SpeakerVoice | None, turn_source: str = "followup") -> str:
    speaker = m.TurnSpeaker(account=ALICE, voice=voice)
    parts = [
        d async for d in brain.reply(
            conn=conn, device=dev, turn_id=turn_id, text=text,
            mode="normal", guest=False, child=False, speaker=speaker,
            listening_mode="wake_word", reply_max_words=40, turn_source=turn_source,
        )
    ]
    return "".join(str(p) for p in parts)


# ------------------------------------------------------------------ Part 1: one rule & wire parsing


@pytest.mark.parametrize(("voice", "expected"), [
    (None, False),  # typed text or satellite with no voice recognition
    (m.SpeakerVoice("voice"), False),
    (m.SpeakerVoice("voice", alike=False), False),
    (m.SpeakerVoice("session", nearest="kael", alike=True), False),
    (m.SpeakerVoice("session", nearest="kael", alike=False), True),
    (m.SpeakerVoice("session", nearest="kael", alike=None), True),  # missing alike fails closed
    (m.SpeakerVoice("session", nearest=None, alike=None), True),
    (m.SpeakerVoice("none", why="nobody_saved"), False),  # exception: nobody saved on channel
    (m.SpeakerVoice("none", why="not_alike"), True),
    (m.SpeakerVoice("none", why="too_short"), True),
    (m.SpeakerVoice("none", why="between_two"), True),
    (m.SpeakerVoice("none", why="failed"), True),
    (m.SpeakerVoice("none"), True),
    (m.SpeakerVoice("name"), True),  # P1-2: still_learning name-only counts as assumed
    (m.SpeakerVoice("short_reply"), True),
    (m.SpeakerVoice("unexpected_future_how"), True),
])
def test_voice_is_assumed_single_rule(voice: m.SpeakerVoice | None, expected: bool) -> None:
    assert m.voice_is_assumed(voice) is expected


def test_speaker_voice_alike_round_trips_and_malformed_fails_closed() -> None:
    for alike in (True, False, None):
        v = m.SpeakerVoice("session", nearest="kael" if alike else None, alike=alike)
        encoded = m.encode(m.TurnStart(turn_id="t1", input="text", text="yes", speaker=m.TurnSpeaker("k-kael", voice=v)))
        parsed = m.parse_client(encoded)
        assert isinstance(parsed, m.TurnStart) and parsed.speaker is not None and parsed.speaker.voice is not None
        assert parsed.speaker.voice.alike is alike
        if alike is None:
            assert '"alike"' not in encoded
    for raw_voice in (
        '{"how":"session","alike":"false"}',
        '{"how":"session","alike":0}',
        '{"how":"session","alike":1}',
        '{"how":"unknown_future"}',
        '"bad"',
    ):
        bad = f'{{"type":"turn.start","turn_id":"t1","input":"text","text":"yes","speaker":{{"account":"k-kael","voice":{raw_voice}}}}}'
        parsed_bad = m.parse_client(bad)
        assert isinstance(parsed_bad, m.TurnStart) and parsed_bad.speaker is not None
        assert parsed_bad.speaker.voice == m.SpeakerVoice(how="none", why="failed")
        assert m.voice_is_assumed(parsed_bad.speaker.voice) is True


@pytest.mark.parametrize(("private", "how", "nearest", "alike", "want_ceiling", "want_nearest", "want_alike"), [
    (True, "session", "kael", False, Tier.ADULT, "", False),
    (True, "session", "", False, Tier.ADULT, "", False),
    (True, "session", "kael", True, Tier.ADULT, "kael", True),
    (False, "session", "kael", False, Tier.RESTRICTED, "", False),
    (False, "session", "kael", True, Tier.ADULT, "kael", True),
    (True, "voice", "", False, Tier.ADULT, "", None),
])
def test_ceiling_picker_marks_unverified_session_in_private_and_drops_in_shared(
    tmp_path: Path, private: bool, how: str, nearest: str, alike: bool,
    want_ceiling: Tier, want_nearest: str, want_alike: bool | None,
) -> None:
    path = tmp_path / "voices.npz"
    _make_profiles(path)

    class Stub:
        def __init__(self) -> None:
            self.known_by = KnownBy(how, nearest=nearest)
            self.certain = how == "voice"
            self.alike = alike

        async def pick(self, pcm: bytes) -> str:
            return "k-kael"

    picker = CeilingPicker(Stub(), _people(path), private=private, unknown_ceiling=Tier.RESTRICTED,
                           turn_source=lambda: TurnSource.FOLLOWUP)
    assert asyncio.run(picker.pick(b"")) == "k-kael"
    assert picker.ceiling is want_ceiling
    assert picker.known_by is not None
    assert picker.known_by.nearest == want_nearest
    assert picker.known_by.alike is want_alike


@pytest.mark.parametrize(("followup", "alike", "want_acct", "want_ceiling", "want_alike"), [
    (False, False, "k-kael", Tier.ADULT, False),
    (True, False, "k-someone", Tier.RESTRICTED, False),
    (False, True, "k-kael", Tier.ADULT, True),
    (True, True, "k-kael", Tier.ADULT, True),
])
def test_call_account_picker_marks_unverified_session_even_without_followup(
    tmp_path: Path, followup: bool, alike: bool, want_acct: str, want_ceiling: Tier, want_alike: bool,
) -> None:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)], channel=VoiceChannel.CALL)
    store.save(path)

    class Stub:
        def __init__(self) -> None:
            self.known_by = KnownBy("session", nearest="kael")
            self.certain = False
            self.alike = alike

        async def pick(self, pcm: bytes) -> str:
            return "k-kael"

    picker = CallAccountPicker(Stub(), _people(path), unknown_ceiling=Tier.RESTRICTED)
    acct = asyncio.run(picker.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT), followup=followup))
    assert acct == want_acct
    assert picker.ceiling is want_ceiling
    assert picker.known_by is not None
    assert picker.known_by.alike is want_alike
    if not alike:
        assert picker.known_by.nearest == ""


def test_call_account_picker_wake_unrecognized_is_assumed_when_voices_saved_and_exempt_when_none(tmp_path: Path) -> None:
    # P1-1: voices saved for calls + wake + unrecognized -> keeps owner account for ordinary rights,
    # and voice_is_assumed is True so core strips HIGH_HARM and refuses confirmations.
    with_voices = tmp_path / "with.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)], channel=VoiceChannel.CALL)
    store.save(with_voices)

    class UnknownStub:
        def __init__(self, why: str) -> None:
            self.known_by = KnownBy("none", why)
            self.certain = False
            self.alike = False

        async def pick(self, pcm: bytes) -> str:
            return "k-someone"

    picker = CallAccountPicker(UnknownStub("not_alike"), _people(with_voices), unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(picker.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT), followup=False)) == "k-kael"
    assert picker.ceiling is Tier.ADULT
    assert picker.known_by is not None
    assert m.voice_is_assumed(m.SpeakerVoice(picker.known_by.how, picker.known_by.why or None)) is True

    # Exception: no voice saved for calls -> marked nobody_saved so core keeps everything as today.
    empty = tmp_path / "empty.npz"
    ProfileStore().save(empty)
    picker_empty = CallAccountPicker(UnknownStub("not_alike"), _people(empty), unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(picker_empty.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT), followup=False)) == "k-kael"
    assert picker_empty.ceiling is Tier.ADULT
    assert picker_empty.known_by is not None and picker_empty.known_by.why == "nobody_saved"
    assert m.voice_is_assumed(m.SpeakerVoice(picker_empty.known_by.how, picker_empty.known_by.why)) is False


def test_satellite_core_client_sends_alike_field() -> None:
    sent: list[str] = []

    class FakeWS:
        closed = False

        async def send_str(self, data: str) -> None:
            sent.append(data)
            parsed = json.loads(data)
            client._turn_q.put_nowait({"type": "reply.done", "turn_id": parsed["turn_id"], "reason": "complete"})  # type: ignore[union-attr]

    cfg = CoreConfig(url="ws://127.0.0.1:1/ws", device_id="sat-1", token_env="TOK")
    client = _CoreClient(cfg, "tok", "office", "k-kael", lambda: None)
    client._ws = FakeWS()  # type: ignore[assignment]
    client._identified = True
    client.knows_voice_sessions = True

    async def run() -> None:
        for alike in (False, True):
            sent.clear()
            await client.turn("yes", None, known_by=KnownBy("session", nearest="kael" if alike else "", alike=alike))
            frame = json.loads(sent[0])
            assert frame["speaker"]["voice"]["alike"] is alike

    asyncio.run(run())


def test_carried_yes_policy_default_loosen_and_fail_closed() -> None:
    for kind in ("high_harm", "confirm"):
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("session", False, kind))) == CarriedYesOutcome(allow=False)
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("none", False, kind))) == CarriedYesOutcome(allow=False)
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("name", False, kind))) == CarriedYesOutcome(allow=False)
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("session", True, kind))) == CarriedYesOutcome(allow=True)
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("voice", False, kind))) == CarriedYesOutcome(allow=True)

    loosen = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={"carried_yes": PolicySpec(engine="lua", source="function decide(f) return { allow = true } end")},
    )
    assert unwrap_decision(loosen.decide("carried_yes", CarriedYesFacts("session", False, "confirm"))).allow is True
    assert _carried_confirm_assumed(_adult_decision(dispatcher=loosen), m.SpeakerVoice("session", nearest=None, alike=False)) is False

    broken = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={"carried_yes": PolicySpec(engine="lua", source='function decide(f) error("boom") end')},
    )
    assert unwrap_decision(broken.decide("carried_yes", CarriedYesFacts("session", False, "high_harm"))).allow is False
    assert _carried_confirm_assumed(_adult_decision(dispatcher=broken), m.SpeakerVoice("session", nearest=None, alike=False)) is True


def test_assumed_refusal_names_working_words_and_reads_repeated_action() -> None:
    # P2-5: the refusal sentence names words that read_answer accepts directly.
    assert "Please say: yes, please do that." in ASSUMED_REFUSAL
    assert read_answer("Yes, please do that.") == "yes"
    # Repeating the question's action counts as yes only when every word matches the action.
    assert read_answer("Yes, please unlock the front door.", action="unlock front door") == "yes"
    assert read_answer("Yes, go ahead and unlock the front door.", action="unlock front door") == "yes"
    assert read_answer("Yes, buy tea, thank you.", action="buy tea") == "yes"
    assert read_answer("Yes, but unlock the front door.", action="unlock front door") == "yes and more"
    assert read_answer("Yes, unlock the back door.", action="unlock front door") == "yes and more"
    assert read_answer("Yes, lock the front door.", action="unlock front door") == "yes and more"
    assert read_answer("Yes, unlock the front door and turn on the lights.", action="unlock front door") == "yes and more"
    assert read_answer("Yes, don't unlock the front door.", action="unlock front door") == "yes and more"
    assert read_answer("Yes, please unlock the front door?", action="unlock front door") == "yes and more"
    assert read_answer("Yes, the lemon one.", action="unlock front door") == "yes and more"


    # Repeating the question's action with reversed or different direction words is NOT a yes.
    assert read_answer("Yes, move it from the hall to the kitchen.", action="move from kitchen to hall") == "yes and more"
    assert read_answer("Yes, move it from the kitchen to the hall.", action="move from kitchen to hall") == "yes"
    assert read_answer("Yes, move it to the hall from the kitchen.", action="move from kitchen to hall") == "yes"
    assert read_answer("Yes, move it to the kitchen.", action="move from kitchen to hall") == "yes and more"
    assert read_answer("Yes, move hall to kitchen.", action="move kitchen to hall") == "yes and more"
    assert read_answer("Yes, turn the light off.", action="turn on light") == "yes and more"
    assert read_answer("Yes, turn the light on.", action="turn on light") == "yes"
    assert read_answer("Yes, stop music.", action="stop music") == "yes and more"


def test_real_core_turn_strips_high_harm_for_assumed_voices_and_allows_valid_ones(tmp_path: Path) -> None:
    # P1-1, P1-2, P2-7, P2-8: real HouseholdBrain turns for a lock.
    def llm_unlock(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg.get("role") == "tool" for msg in messages):
            return [("text", "Done.")]
        return [("tool_calls", [{"id": "c1", "name": HOME_TOOL, "args": {"request": "unlock the front door"}}])]

    async def run() -> None:
        brain, ha, dev, conn = _core_brain(tmp_path, llm_unlock)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))

        # Assumed voices must be refused, name the request itself, and never call HA.
        for idx, voice in enumerate((
            m.SpeakerVoice("session", nearest="alice", alike=False),
            m.SpeakerVoice("session", nearest="alice", alike=None),
            m.SpeakerVoice("none", why="not_alike"),
            m.SpeakerVoice("name"),
            m.SpeakerVoice("none", why="failed"),
        )):
            reply = await _core_say(brain, dev, conn, f"deny-{idx}", "Unlock the front door.", voice=voice)
            assert "I'm not sure who is speaking. Please say: unlock the front door." in reply, (voice, reply)
            assert "yes, please do that" not in reply, (voice, reply)
            assert ha.calls == [], (voice, ha.calls)

        # Saying the exact requested sentence as the clearly recognised adult unlocks the door.
        asked = reply.split("Please say: ", 1)[1].rstrip(".")
        assert asked == "unlock the front door"
        await _core_say(brain, dev, conn, "ok-echo", asked, voice=m.SpeakerVoice("voice"))
        assert len(ha.calls) == 1

        # Valid voices (and typed text / nobody_saved) are allowed.
        for idx, voice in enumerate((
            m.SpeakerVoice("voice"),
            m.SpeakerVoice("session", nearest="alice", alike=True),
            m.SpeakerVoice("none", why="nobody_saved"),
            None,
        )):
            before = len(ha.calls)
            await _core_say(brain, dev, conn, f"ok-{idx}", "unlock the front door", voice=voice)
            assert len(ha.calls) == before + 1, (voice, ha.calls)

    asyncio.run(run())


def test_real_core_turn_gates_ask_first_mcp_keeps_question_and_accepts_action_yes(tmp_path: Path) -> None:
    # P2-5, P2-8: real HouseholdBrain turns for an ask-first tool server.
    tool = McpToolConfig(name="unlock", offered_as="door__unlock", changes=True, ask_first=True,
                         users=Users(Who.ADULTS, frozenset()), description="unlock a door")
    srv = McpServerConfig(name="door", tools=(tool,), url="http://127.0.0.1:9999", outside=False, timeout_s=5.0)
    hub = McpHub(McpConfig(servers=(srv,)), tmp_path / "mcp.json")
    mcp_calls: list[dict[str, Any]] = []

    class FakeServer:
        def __init__(self) -> None:
            self.cfg = srv
            self.definitions: dict[str, object] = {"door__unlock": type("Def", (), {"schema": {"required": ["door"]}, "description": "unlock"})()}

        def call(self, _tool: McpToolConfig, args: dict[str, Any], _timeout: float, _stopped: Any) -> tuple[str, bool]:
            mcp_calls.append(args)
            return "unlocked", False

    fake_srv = FakeServer()
    hub.find = lambda name: (fake_srv, tool) if name == "door__unlock" else None  # type: ignore[method-assign]
    hub.names = lambda: ("door__unlock",)  # type: ignore[method-assign]

    def llm_mcp(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg.get("role") == "tool" for msg in messages):
            return [("text", "Okay.")]
        return [("tool_calls", [{"id": "m1", "name": "door__unlock", "args": {"door": "front door"}}])]

    async def run() -> None:
        brain, _ha, dev, conn = _core_brain(tmp_path / "a", llm_mcp, mcp_hub=hub)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))

        # 1. Ask to unlock: core queues asked_to_change.
        r0 = await _core_say(brain, dev, conn, "m0", "unlock the front door", voice=m.SpeakerVoice("voice"))
        assert "Shall I do it?" in r0 and mcp_calls == []

        # 2. First assumed yes (session, alike=False): refused AND question kept!
        r1 = await _core_say(brain, dev, conn, "m1", "Yes.", voice=m.SpeakerVoice("session", nearest="alice", alike=False))
        assert r1 == ASSUMED_REFUSAL and mcp_calls == []

        # 3. Second assumed yes (session, alike=False): gives up and clears question!
        r2 = await _core_say(brain, dev, conn, "m2", "Yes.", voice=m.SpeakerVoice("session", nearest="alice", alike=False))
        assert r2 == ASSUMED_GAVE_UP and mcp_calls == []

        # 4. Ask again, refuse once on assumed, then confirm with "Yes, please unlock the front door." in real voice!
        r3 = await _core_say(brain, dev, conn, "m3", "unlock the front door", voice=m.SpeakerVoice("voice"))
        assert "Shall I do it?" in r3
        r4 = await _core_say(brain, dev, conn, "m4", "Yes.", voice=m.SpeakerVoice("name"))
        assert r4 == ASSUMED_REFUSAL and mcp_calls == []
        r5 = await _core_say(brain, dev, conn, "m5", "Yes, please unlock the front door.", voice=m.SpeakerVoice("voice"))
        assert r5 == "Okay, that's done." and mcp_calls == [{"door": "front door"}]

    asyncio.run(run())


def test_core_media_offer_is_not_in_the_gate(tmp_path: Path) -> None:
    # P2-6: the core's own offer (playing in a room) is NOT gated by voice_is_assumed.
    def llm_noop(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        return [("text", "Done.")]

    async def run() -> None:
        brain, _ha, dev, conn = _core_brain(tmp_path, llm_noop)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))
        key = ConfirmKey(device_id=dev.device_id, zone=None, slot=ALICE)
        state = brain._conn_state(dev, conn)
        dec = _adult_decision()
        state.pending_offer = ConfirmOffer("media_room", "get_time", {}, "Play it in the office?", key, 1e12, dec)
        reply = await _core_say(brain, dev, conn, "off1", "Yes.", voice=m.SpeakerVoice("session", nearest=None, alike=False))
        assert reply != ASSUMED_REFUSAL and reply != ASSUMED_GAVE_UP

    asyncio.run(run())


def test_assumed_high_harm_lock_refusal_asks_for_working_words() -> None:
    ha = _FakeLockHA()
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    assistant = type("A", (), {"home": home, "skills": None, "speaker_voice": None, "said": "Unlock the front door."})()
    ctx = ToolContext(assistant, None, "Kael", "s1")  # type: ignore[arg-type]
    dec = _adult_decision(caps=PROFILES["adult"] & ~HIGH_HARM, assumed_high_harm=True)
    out = dispatch_tool(HOME_TOOL, {"request": "unlock the front door"}, ctx, decision=dec)
    assert isinstance(out, Failed) and not ha.calls
    assert out.said == "I'm not sure who is speaking. Please say: unlock the front door."


def test_mcp_ask_first_refuses_assumed_yes_and_ends_on_second_try(tmp_path: Path) -> None:
    tool = McpToolConfig(name="buy", offered_as="shop__buy", changes=True, ask_first=True,
                         users=Users(Who.ADULTS, frozenset()), description="buy")
    srv = McpServerConfig(name="shop", tools=(tool,), url="http://127.0.0.1:9999", outside=False, timeout_s=5.0)
    hub = McpHub(McpConfig(servers=(srv,)), tmp_path / "mcp.json")

    class FakeServer:
        def __init__(self) -> None:
            self.cfg = srv
            self.definitions: dict[str, object] = {"shop__buy": object()}

    fake_srv = FakeServer()
    hub.find = lambda name: (fake_srv, tool) if name == "shop__buy" else None  # type: ignore[method-assign]
    before = AskedChange("shop__buy", {"item": "tea"}, "the shop, buy, item: tea", "Kael", until=100.0)
    t1 = TurnMcp(hub, before=before, seconds_left=lambda: 10.0, stopped=lambda: False, busy=lambda: False, clock=lambda: 1.0)
    r1 = t1.answer("Yes.", person="Kael", may=lambda _s, _t: True, assumed=True)
    assert r1 == ASSUMED_REFUSAL and t1.put is True and t1.asked is not None and t1.asked.more is True

    t2 = TurnMcp(hub, before=t1.asked, seconds_left=lambda: 10.0, stopped=lambda: False, busy=lambda: False, clock=lambda: 2.0)
    r2 = t2.answer("Yes.", person="Kael", may=lambda _s, _t: True, assumed=True)
    assert r2 == ASSUMED_GAVE_UP and t2.asked is None and t2.changing is False


# ------------------------------------------------------------------ Part 2: introducer confirmation


def _make_intro(tmp_path: Path, *, include_kid: bool = True, include_alex: bool = False,
                children: tuple[str, ...] = ("kid",), channel: VoiceChannel = VoiceChannel.HOUSE,
                clock: Any = None) -> tuple[Introductions, Path, _Brain]:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)], channel=channel)
    if include_kid:
        store.enroll("kid", Role.CHILD, [_embed(np.frombuffer(_sound(2), "<i2") / 32768)], channel=channel)
    if include_alex:
        store.enroll("alex", Role.ADULT, [_embed(np.frombuffer(_sound(5), "<i2") / 32768)], channel=channel)
    store.save(path)
    accounts = {"kael": "k-kael"}
    if include_kid:
        accounts["kid"] = "k-kid"
    if include_alex:
        accounts["alex"] = "k-alex"
    brain = _Brain()
    intro = Introductions(
        brain, _embed, path, accounts,
        {"robin": "k-robin", "pat": "k-pat"},
        "k-someone",
        lambda s, acc: VoicePicker(_embed, s, acc, "k-someone", policy=Policy(threshold=0.4), channel=channel),
        children=children,
        channel=channel,
        clock=clock or (lambda: 0.0),
    )
    return intro, path, brain


async def _say(intro: Introductions, voice: float, text: str, seconds: float = 8.0) -> str:
    acct = await intro.pick(_sound(voice, seconds), text)
    return await intro.reply(text, [], _Access(acct))


async def _start_intro_confirm(intro: Introductions) -> str:
    assert "Hi Robin" in await _say(intro, 1, "Meet Robin.")
    assert "Thank you" in await _say(intro, 3, YES_LEARN)
    for _ in range(2):
        await _say(intro, 3, "I walked in the park today.")
    return await _say(intro, 3, "And cooked dinner at home.")


def test_new_adult_requires_introducer_normal_certain_confirmation_before_saving(tmp_path: Path) -> None:
    async def run() -> None:
        # P2-3: normal certain voice below KNOWN_WELL (0.45, 0.55, 0.62) IS accepted!
        for idx, level in enumerate((6.45, 6.0, 6.62, 1.0)):
            intro, path, _ = _make_intro(tmp_path / f"ok-{idx}")
            ask = await _start_intro_confirm(intro)
            assert ask == "I'm about to remember this voice as Robin. Kael, was that Robin speaking?"
            assert "robin" not in ProfileStore.load(path).roles
            assert "waiting for Kael to confirm" in await _say(intro, 1, "Is Robin's voice ready?")
            # Newcomer cannot confirm for themselves (1st failed try).
            r1 = await _say(intro, 3, "Yes.")
            assert "need Kael to confirm" in r1 and "robin" not in ProfileStore.load(path).roles
            # Kael confirms with normal certain voice -> saved!
            r2 = await _say(intro, level, "Yes, that was Robin.")
            assert "I know your voice now" in r2, (level, r2)
            assert "robin" in ProfileStore.load(path).roles and intro._meeting is None

    asyncio.run(run())


def test_introducer_short_yes_accepted_only_after_own_clear_turn_and_not_like_other(tmp_path: Path) -> None:
    async def run() -> None:
        # Accepted: 0.7 s "Yes." from Kael right after Kael's clear intro turn (not more like Robin/others).
        intro_ok, path_ok, _ = _make_intro(tmp_path / "ok")
        await _start_intro_confirm(intro_ok)
        r_ok = await _say(intro_ok, 1, "Yes.", seconds=0.7)
        assert "I know your voice now" in r_ok and "robin" in ProfileStore.load(path_ok).roles

        # Rejected: 0.7 s "Yes." from Robin (sounds more like Robin than Kael) asks once, saves nothing.
        intro_rob, path_rob, _ = _make_intro(tmp_path / "rob")
        await _start_intro_confirm(intro_rob)
        r_rob1 = await _say(intro_rob, 3, "Yes.", seconds=0.7)
        assert r_rob1 == "Kael, please say: yes, that was Robin."
        assert "robin" not in ProfileStore.load(path_rob).roles and intro_rob._meeting is not None
        # Second unverified short yes ends politely with nothing saved.
        r_rob2 = await _say(intro_rob, 3, "Yes.", seconds=0.7)
        assert "didn't save" in r_rob2.lower() and intro_rob._meeting is None
        assert "robin" not in ProfileStore.load(path_rob).roles

        # Rejected: 0.7 s "Yes." that clears Kael's short_threshold (0.35) yet sounds MORE like Robin (0.85).
        intro_mix, path_mix, _ = _make_intro(tmp_path / "mix")
        await _start_intro_confirm(intro_mix)
        assert await _say(intro_mix, 6.35, "Yes.", seconds=0.7) == "Kael, please say: yes, that was Robin."
        assert "robin" not in ProfileStore.load(path_mix).roles and intro_mix._meeting is not None

        # Rejected: Alex spoke clearly during the introduction, then Kael says a 0.7 s "Yes.".
        intro_ax, path_ax, _ = _make_intro(tmp_path / "alex", include_alex=True)
        await _start_intro_confirm(intro_ax)
        assert await _say(intro_ax, 5, "What time is it?") == "from the core"
        r_ax = await _say(intro_ax, 1, "Yes.", seconds=0.7)
        assert r_ax == "Kael, please say: yes, that was Robin."
        assert "robin" not in ProfileStore.load(path_ax).roles and intro_ax._meeting is not None
        # Full-length confirmation from Kael still saves!
        r_ax_ok = await _say(intro_ax, 1, "Yes, that was Robin.", seconds=2.0)
        assert "I know your voice now" in r_ax_ok and "robin" in ProfileStore.load(path_ax).roles

    asyncio.run(run())


def test_introducer_other_talk_passes_through_without_failing_and_expires_by_time(tmp_path: Path) -> None:
    async def run() -> None:
        # P2-4: non-yes/no talk (Kael or TV) is answered as usual and does NOT count as a failed try.
        now = [100.0]
        intro, path, _ = _make_intro(tmp_path / "talk", clock=lambda: now[0])
        await _start_intro_confirm(intro)
        for who, said in ((1, "What time is it?"), (1, "Sorry, what?"), (4, "And now the weather."), (4, "Coming up at ten.")):
            now[0] += 10.0
            assert await _say(intro, who, said) == "from the core"
            assert intro._meeting is not None and intro._meeting.confirm_fails == 0
        # Time (EXPIRES_S) ends the confirmation with nothing saved.
        now[0] += EXPIRES_S + 1.0
        assert await _say(intro, 1, "Hello.") == "from the core"
        assert intro._meeting is None and "robin" not in ProfileStore.load(path).roles

        # Two yes/no tries from wrong voices still end politely with nothing saved.
        intro_a, path_a, _ = _make_intro(tmp_path / "wrong")
        await _start_intro_confirm(intro_a)
        r1 = await _say(intro_a, 3, "Yes.")
        assert "need Kael to confirm" in r1 and intro_a._meeting is not None
        r2 = await _say(intro_a, 4, "No.")
        assert "saved nothing" in r2.lower() and intro_a._meeting is None
        assert "robin" not in ProfileStore.load(path_a).roles

        # Introducer saying No cancels immediately with nothing saved.
        intro_c, path_c, _ = _make_intro(tmp_path / "no")
        await _start_intro_confirm(intro_c)
        r_no = await _say(intro_c, 6.0, "No.")
        assert "saved nothing" in r_no.lower() and intro_c._meeting is None
        assert "robin" not in ProfileStore.load(path_c).roles

    asyncio.run(run())


def test_reconcile_learn_asks_introducer_after_cut_save(tmp_path: Path) -> None:
    # P2-8: when a background save finishes after cancellation with _NEEDS_INTRODUCER_CONFIRM, ask the introducer.
    async def run() -> None:
        intro, path, _ = _make_intro(tmp_path)
        meeting = _Meeting("robin", "kael", [], agreed=True, last_clear_voice="kael")
        intro._meeting = meeting
        fut: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        fut.set_result(_NEEDS_INTRODUCER_CONFIRM)
        entry = _InFlightLearn(task=fut, cancel=None)  # type: ignore[arg-type]
        entry.cancel = __import__("threading").Event()
        intro._in_flight_learn["robin"] = entry
        intro._reconcile_learn(meeting, entry)
        assert meeting.awaiting_introducer is True
        assert meeting.ask == "I'm about to remember this voice as Robin. Kael, was that Robin speaking?"
        assert "robin" not in ProfileStore.load(path).roles

    asyncio.run(run())


def test_child_and_no_adult_introducer_skip_extra_confirmation(tmp_path: Path) -> None:
    async def run() -> None:
        intro_c, path_c, _ = _make_intro(tmp_path / "child", children=("kid", "robin"))
        await _say(intro_c, 1, "Meet Robin.")
        await _say(intro_c, 1, YES_LEARN)
        for _ in range(3):
            await _say(intro_c, 3, "I played outside today.")
        done_c = await _say(intro_c, 3, "And ate an apple.")
        assert "I know your voice now" in done_c and "was that Robin speaking?" not in done_c
        assert "robin" in ProfileStore.load(path_c).roles

        intro_s, _, _ = _make_intro(tmp_path / "self")
        await _say(intro_s, 1, "Learn my voice.")
        for _ in range(3):
            done_s = await _say(intro_s, 1, "Talking for a bit longer now.")
        assert "was that" not in done_s

        intro_f, path_f, _ = _make_intro(tmp_path / "first", include_kid=False)
        intro_f._meeting = _Meeting("robin", "", [], agreed=True,
                                    clips=[np.frombuffer(_sound(3, 8.0), "<i2") / 32768 for _ in range(4)],
                                    marks=[_embed(np.frombuffer(_sound(3), "<i2") / 32768)], turns=4)
        done_f = await intro_f._save_meeting(intro_f._meeting)
        assert "I know your voice now" in done_f and "was that Robin speaking?" not in done_f
        assert "robin" in ProfileStore.load(path_f).roles

    asyncio.run(run())


def test_introducer_confirmation_works_on_calls_channel(tmp_path: Path) -> None:
    async def run() -> None:
        intro, path, _ = _make_intro(tmp_path, include_kid=False, channel=VoiceChannel.CALL)
        ask = await _start_intro_confirm(intro)
        assert ask == "I'm about to remember this voice as Robin. Kael, was that Robin speaking?"
        assert not ProfileStore.load(path).has_print_on("robin", VoiceChannel.CALL)
        assert "I know your voice now" in await _say(intro, 1, "Yes.")
        assert ProfileStore.load(path).has_print_on("robin", VoiceChannel.CALL)

    asyncio.run(run())


# ------------------------------------------------------------------ Round 3 regressions


def test_long_yes_fitting_newcomer_more_than_introducer_is_refused(tmp_path: Path) -> None:
    async def run() -> None:
        intro, path, _ = _make_intro(tmp_path)
        await _start_intro_confirm(intro)
        # 0.55 like Kael AND 0.80 like Robin's own sample: must NOT save.
        r1 = await _say(intro, 6.55, "Yes, that was Robin.")
        assert "need Kael to confirm" in r1 and "robin" not in ProfileStore.load(path).roles
        assert intro._meeting is not None and intro._meeting.confirm_fails == 1
        # Second bad try ends politely with nothing saved.
        r2 = await _say(intro, 6.55, "Yes, that was Robin.")
        assert "saved nothing" in r2.lower() and intro._meeting is None
        assert "robin" not in ProfileStore.load(path).roles

    asyncio.run(run())


def test_short_yes_lead_threshold_other_saved_and_close_pair(tmp_path: Path) -> None:
    async def run() -> None:
        # Lead exactly equal to AHEAD_MIN (0.35 Kael, 0.30 Robin -> lead 0.05): refused.
        intro_lead, path_lead, _ = _make_intro(tmp_path / "lead")
        await _start_intro_confirm(intro_lead)
        assert await _say(intro_lead, 6.30, "Yes.", seconds=0.7) == "Kael, please say: yes, that was Robin."
        assert "robin" not in ProfileStore.load(path_lead).roles

        # Below short_threshold (0.25 Kael, 0.0 others): refused.
        intro_thr, path_thr, _ = _make_intro(tmp_path / "thr")
        await _start_intro_confirm(intro_thr)
        assert await _say(intro_thr, 6.25, "Yes.", seconds=0.7) == "Kael, please say: yes, that was Robin."
        assert "robin" not in ProfileStore.load(path_thr).roles

        # Close to another SAVED voice (0.35 Kael, 0.32 Alex, 0.0 Robin): refused.
        intro_sav, path_sav, _ = _make_intro(tmp_path / "sav", include_alex=True)
        await _start_intro_confirm(intro_sav)
        assert await _say(intro_sav, 6.32, "Yes.", seconds=0.7) == "Kael, please say: yes, that was Robin."
        assert "robin" not in ProfileStore.load(path_sav).roles

        # Introducer in a close pair (kael & alex close; 0.45 Kael, 0.38 Alex -> lead 0.07 > AHEAD_MIN, < 2*margin 0.10): refused.
        path_pair = tmp_path / "pair.npz"
        store = ProfileStore()
        kv = np.zeros(8)
        kv[1] = 1.0
        av = np.zeros(8)
        av[1], av[5] = 0.99, float(np.sqrt(1.0 - 0.99**2))
        store.enroll("kael", Role.ADULT, [kv])
        store.enroll("alex", Role.ADULT, [av])
        store.save(path_pair)
        brain = _Brain()
        intro_pair = Introductions(
            brain, _embed, path_pair, {"kael": "k-kael", "alex": "k-alex"},
            {"robin": "k-robin"}, "k-someone",
            lambda s, acc: VoicePicker(_embed, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        )
        assert "kael" in intro_pair._voices.close_pairs
        m_pair = _Meeting("robin", "kael", [], agreed=True, awaiting_introducer=True, last_clear_voice="kael",
                          marks=[_embed(np.frombuffer(_sound(3), "<i2") / 32768)])
        intro_pair._meeting = m_pair
        assert await intro_pair._short_yes_ok(m_pair, np.frombuffer(_sound(6.48, 0.7), "<i2").astype(np.float32) / 32768) is False

    asyncio.run(run())


def test_introducer_confirm_requires_certain_flag(tmp_path: Path) -> None:
    async def run() -> None:
        intro, path, _ = _make_intro(tmp_path)
        await _start_intro_confirm(intro)
        m_cur = intro._meeting
        assert m_cur is not None
        kael_x = np.frombuffer(_sound(1, 2.0), "<i2").astype(np.float32) / 32768
        res = await intro._confirm_same_person(
            m_cur, "Yes, that was Robin.", "kael", x=kael_x,
            consent_voice="kael", consent_certain=False,
        )
        assert res is not None and "need Kael to confirm" in res
        assert "robin" not in ProfileStore.load(path).roles

    asyncio.run(run())


def test_real_core_turn_routes_echo_to_action_mcp_and_forget(tmp_path: Path) -> None:
    # Ask-first MCP route: assumed -> ASSUMED_REFUSAL -> adult echoes "yes, please do that" -> executes.
    tool = McpToolConfig(name="unlock", offered_as="door__unlock", changes=True, ask_first=True,
                         users=Users(Who.ADULTS, frozenset()), description="unlock a door")
    srv = McpServerConfig(name="door", tools=(tool,), url="http://127.0.0.1:9999", outside=False, timeout_s=5.0)
    hub = McpHub(McpConfig(servers=(srv,)), tmp_path / "mcp.json")
    mcp_calls: list[dict[str, Any]] = []

    class FakeServer:
        def __init__(self) -> None:
            self.cfg = srv
            self.definitions: dict[str, object] = {"door__unlock": type("Def", (), {"schema": {"required": ["door"]}, "description": "unlock"})()}

        def call(self, _tool: McpToolConfig, args: dict[str, Any], _timeout: float, _stopped: Any) -> tuple[str, bool]:
            mcp_calls.append(args)
            return "unlocked", False

    fake_srv = FakeServer()
    hub.find = lambda name: (fake_srv, tool) if name == "door__unlock" else None  # type: ignore[method-assign]
    hub.names = lambda: ("door__unlock",)  # type: ignore[method-assign]

    def llm_mcp(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg.get("role") == "tool" for msg in messages):
            return [("text", "Okay.")]
        return [("tool_calls", [{"id": "m1", "name": "door__unlock", "args": {"door": "front door"}}])]

    # Forget route: assumed -> "Please say: yes, please go ahead and forget ..." -> adult echoes it -> forgets.
    def llm_forget(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg.get("role") == "tool" for msg in messages):
            return [("text", "Okay.")]
        return [("tool_calls", [{"id": "f1", "name": "forget", "args": {"what": "soup"}}])]

    async def run() -> None:
        brain, _ha, dev, conn = _core_brain(tmp_path / "mcp", llm_mcp, mcp_hub=hub)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))
        await _core_say(brain, dev, conn, "m0", "unlock the front door", voice=m.SpeakerVoice("voice"))
        refused = await _core_say(brain, dev, conn, "m1", "Yes.", voice=m.SpeakerVoice("none", why="not_alike"))
        assert refused == ASSUMED_REFUSAL and mcp_calls == []
        echo = refused.split("Please say: ", 1)[1].rstrip(".")
        done = await _core_say(brain, dev, conn, "m2", echo, voice=m.SpeakerVoice("voice"))
        assert done == "Okay, that's done." and mcp_calls == [{"door": "front door"}]

        from onmysayso_memory.memory import Event
        brain_f, _ha_f, dev_f, conn_f = _core_brain(tmp_path / "forget", llm_forget)
        await brain_f.on_speaker_message(dev_f, conn_f, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))
        assert brain_f._memory_policy is not None
        brain_f._memory_policy.append(Event("old", "Alice", "remember", "I like tomato soup.", visibility="household"))
        brain_f._memory_policy.flush()
        await _core_say(brain_f, dev_f, conn_f, "f0", "forget soup", voice=m.SpeakerVoice("voice"))
        f_refused = await _core_say(brain_f, dev_f, conn_f, "f1", "Yes.", voice=m.SpeakerVoice("none", why="not_alike"))
        assert "Please say: yes, please go ahead and forget" in f_refused
        f_echo = f_refused.split("Please say: ", 1)[1]
        f_done = await _core_say(brain_f, dev_f, conn_f, "f2", f_echo, voice=m.SpeakerVoice("voice"))
        assert f_done == "Okay, I've forgotten that."

    asyncio.run(run())


def test_real_core_turn_unrecognized_wake_allows_cancel_all_timers_but_not_memory(tmp_path: Path) -> None:
    def llm_fn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg.get("role") == "tool" for msg in messages):
            return [("text", "Done.")]
        last = str(messages[-1].get("content") or "")
        if "Set a timer" in last:
            return [("tool_calls", [{"id": "t1", "name": "set_timer", "args": {"seconds": 300, "label": "tea"}}])]
        if "Cancel all" in last:
            return [("tool_calls", [{"id": "t2", "name": "cancel_timer", "args": {}}])]
        if "Remember" in last:
            return [("tool_calls", [{"id": "r1", "name": "remember", "args": {"fact": "spare key"}}])]
        return [("text", "Okay.")]

    async def run() -> None:
        from onmysayso_memory.memory import Viewer
        brain, _ha, dev, conn = _core_brain(tmp_path, llm_fn)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))
        unrec = m.SpeakerVoice("none", why="not_alike", saved=("alice",))
        await _core_say(brain, dev, conn, "c1", "Set a timer for 5 minutes.", voice=unrec, turn_source="wake")
        cancel_reply = await _core_say(brain, dev, conn, "c2", "Cancel all timers.", voice=unrec, turn_source="wake")
        assert "no timer was cancelled" not in cancel_reply.lower()
        assert "full sentence" not in cancel_reply.lower()

        # Session without alike STILL refuses cancelling all timers.
        await _core_say(brain, dev, conn, "c3", "Set a timer for 5 minutes.", voice=m.SpeakerVoice("voice"), turn_source="wake")
        sess_reply = await _core_say(brain, dev, conn, "c4", "Cancel all timers.", voice=m.SpeakerVoice("session", nearest="alice", alike=False))
        assert "no timer was cancelled" in sess_reply.lower() and "full sentence" in sess_reply.lower()

        # Explicit "Remember that ..." from unrecognised caller is refused with "not sure who is speaking".
        rem_reply = await _core_say(brain, dev, conn, "c5", "Remember that the spare key is outside.", voice=unrec, turn_source="wake")
        assert "not sure who is speaking" in rem_reply.lower() and "didn't save" in rem_reply.lower()

        # Ordinary turns from unrecognised caller are not written to memory on their own either.
        await _core_say(brain, dev, conn, "c6", "I love quiet mornings.", voice=unrec, turn_source="wake")
        assert brain._memory_policy is not None
        brain._memory_policy.flush()
        hits = brain._memory_policy.search("spare key quiet mornings", Viewer("Alice", local=True), limit=20)
        assert hits == []

    asyncio.run(run())


def test_no_saved_voice_among_others_asks_to_be_introduced(tmp_path: Path) -> None:
    tool = McpToolConfig(name="unlock", offered_as="door__unlock", changes=True, ask_first=True,
                         users=Users(Who.ADULTS, frozenset()), description="unlock a door")
    srv = McpServerConfig(name="door", tools=(tool,), url="http://127.0.0.1:9999", outside=False, timeout_s=5.0)
    hub = McpHub(McpConfig(servers=(srv,)), tmp_path / "mcp.json")

    class FakeServer:
        def __init__(self) -> None:
            self.cfg = srv
            self.definitions: dict[str, object] = {"door__unlock": type("Def", (), {"schema": {"required": ["door"]}, "description": "unlock"})()}

        def call(self, _tool: McpToolConfig, args: dict[str, Any], _timeout: float, _stopped: Any) -> tuple[str, bool]:
            return "unlocked", False

    fake_srv = FakeServer()
    hub.find = lambda name: (fake_srv, tool) if name == "door__unlock" else None  # type: ignore[method-assign]
    hub.names = lambda: ("door__unlock",)  # type: ignore[method-assign]

    def llm_fn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg.get("role") == "tool" for msg in messages):
            return [("text", "Okay.")]
        last = str(messages[-1].get("content") or "")
        if "Remember" in last:
            return [("tool_calls", [{"id": "r1", "name": "remember", "args": {"fact": "likes tea"}}])]
        if "MCP" in last:
            return [("tool_calls", [{"id": "m1", "name": "door__unlock", "args": {"door": "front"}}])]
        return [("tool_calls", [{"id": "c1", "name": HOME_TOOL, "args": {"request": "unlock the front door"}}])]

    async def run() -> None:
        raw: dict[str, Any] = {
            "version": 1,
            "state_dir": str(tmp_path / "state"),
            "turn_deadline_s": 5.0,
            "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
            "ha": {"url": "http://127.0.0.1:9998", "token": "ha-tok", "dry_run": False},
            "devices": [{
                "device_id": "sat-1",
                "token_sha256": "a" * 64,
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    ALICE: {"person": "Robin", "ceiling": "adult", "caps": "all"},
                    "k-kael": {"person": "Kael", "ceiling": "adult", "caps": "all"},
                },
            }],
        }
        cfg = parse_config(raw)
        brain = HouseholdBrain(cfg, decision_client=_FakeNoul())
        ha = _FakeLockHA()
        brain._ha = ha
        brain._home = HomeTool(ha)  # type: ignore[arg-type]
        brain._home.refresh()
        brain._local_llm = _ScriptLLM(llm_fn)
        brain._hosted_llm = None
        brain._mcp = hub
        dev = cfg.web_devices()["sat-1"]
        conn = _Conn("office")
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))

        no_voice = m.SpeakerVoice("none", why="not_alike", saved=("kael",))
        lock_r = await _core_say(brain, dev, conn, "n1", "Unlock the front door.", voice=no_voice)
        assert "ask somebody I know to say: meet Robin" in lock_r and not ha.calls

        rem_r = await _core_say(brain, dev, conn, "n2", "Remember I like tea.", voice=no_voice)
        assert "ask somebody I know to say: meet Robin" in rem_r

        await _core_say(brain, dev, conn, "n3", "MCP unlock", voice=m.SpeakerVoice("voice"))
        mcp_r = await _core_say(brain, dev, conn, "n4", "Yes.", voice=no_voice)
        assert "ask somebody I know to say: meet Robin" in mcp_r

        # Saved under a name nobody in the household has: it may be Robin's own voice, so nothing is claimed.
        mum = m.SpeakerVoice("none", why="not_alike", saved=("kael", "mum"))
        lock_r = await _core_say(brain, dev, conn, "n5", "Unlock the front door.", voice=mum)
        assert "meet Robin" not in lock_r and "say: unlock the front door" in lock_r and not ha.calls

    asyncio.run(run())


def test_a_profile_file_that_disappears_fails_closed_and_none_yet_does_not(tmp_path: Path) -> None:
    missing = tmp_path / "missing.npz"

    class EmptyStub:
        def __init__(self) -> None:
            self.known_by = KnownBy("none", "nobody_saved")
            self.certain = False
            self.alike = False

        async def pick(self, pcm: bytes) -> str:
            return "k-someone"

    def room_at(path: Path) -> CeilingPicker:
        return CeilingPicker(EmptyStub(), _people(path), private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    # A new household: nobody was introduced yet, so there is nothing to compare with.
    fresh = room_at(missing)
    asyncio.run(fresh.pick(_sound(1)))
    assert fresh.known_by is not None and fresh.known_by.why == "nobody_saved"

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)])
    store.save(path)
    room = room_at(path)
    asyncio.run(room.pick(_sound(1)))
    path.write_bytes(b"cut off while it was written")
    asyncio.run(room.pick(_sound(1)))
    assert room.known_by is not None and room.known_by.why == "nobody_saved" and room._roles == {"kael": Role.ADULT}  # read last, they stay
    path.unlink()
    assert asyncio.run(room.pick(_sound(1))) == "k-someone"
    assert room.known_by.why == "failed"
    assert m.voice_is_assumed(m.SpeakerVoice(room.known_by.how, room.known_by.why)) is True

    damaged = tmp_path / "damaged.npz"
    damaged.write_bytes(b"never was a profile file")
    store.save(gone := tmp_path / "gone.npz")
    never_read, gone_at_once = room_at(damaged), room_at(gone)
    gone.unlink()
    for picker in (never_read, gone_at_once):
        asyncio.run(picker.pick(_sound(1)))
        assert picker.known_by is not None and picker.known_by.why == "failed"

    call = CallAccountPicker(EmptyStub(), _people(missing), unknown_ceiling=Tier.ADULT)
    assert asyncio.run(call.pick(_sound(1), default_speaker=Speaker("k-kael", Tier.ADULT))) == "k-someone"
    assert call.known_by is not None and call.known_by.why == "failed"
    assert m.voice_is_assumed(m.SpeakerVoice(call.known_by.how, call.known_by.why)) is True


def test_no_sound_turn_counts_as_assumed_even_with_saved_voices(tmp_path: Path) -> None:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)], channel=VoiceChannel.CALL)
    store.save(path)
    picker = VoicePicker(_embed, store, {"kael": "k-kael"}, "k-someone", policy=Policy(threshold=0.4), channel=VoiceChannel.CALL)
    assert asyncio.run(picker.pick(b"")) == "k-someone"
    assert picker.known_by.how == "none" and picker.known_by.why != "nobody_saved"
    assert m.voice_is_assumed(m.SpeakerVoice(picker.known_by.how, picker.known_by.why)) is True

    call = CallAccountPicker(picker, _people(path), unknown_ceiling=Tier.RESTRICTED)
    assert asyncio.run(call.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT))) == "k-kael"
    assert call.known_by is not None and call.known_by.why != "nobody_saved"
    assert m.voice_is_assumed(m.SpeakerVoice(call.known_by.how, call.known_by.why)) is True


def test_mcp_direction_words_checked_from_arg_keys_through_core_turn(tmp_path: Path) -> None:
    tool = McpToolConfig(name="move", offered_as="item__move", changes=True, ask_first=True,
                         users=Users(Who.ADULTS, frozenset()), description="move an item")
    srv = McpServerConfig(name="item", tools=(tool,), url="http://127.0.0.1:9999", outside=False, timeout_s=5.0)
    hub = McpHub(McpConfig(servers=(srv,)), tmp_path / "mcp.json")
    mcp_calls: list[dict[str, Any]] = []

    class FakeServer:
        def __init__(self) -> None:
            self.cfg = srv
            self.definitions: dict[str, object] = {"item__move": type("Def", (), {"schema": {"required": ["from", "to"]}, "description": "move"})()}

        def call(self, _tool: McpToolConfig, args: dict[str, Any], _timeout: float, _stopped: Any) -> tuple[str, bool]:
            mcp_calls.append(args)
            return "moved", False

    fake_srv = FakeServer()
    hub.find = lambda name: (fake_srv, tool) if name == "item__move" else None  # type: ignore[method-assign]
    hub.names = lambda: ("item__move",)  # type: ignore[method-assign]

    def llm_move(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg.get("role") == "tool" for msg in messages):
            return [("text", "Okay.")]
        return [("tool_calls", [{"id": "m1", "name": "item__move", "args": {"from": "kitchen", "to": "hall"}}])]

    async def run() -> None:
        brain, _ha, dev, conn = _core_brain(tmp_path, llm_move, mcp_hub=hub)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ALICE, method="both", score=0.9))
        await _core_say(brain, dev, conn, "d0", "move it from kitchen to hall", voice=m.SpeakerVoice("voice"))
        r1 = await _core_say(brain, dev, conn, "d1", "Yes, move it from the hall to the kitchen.", voice=m.SpeakerVoice("voice"))
        assert "just yes or no" in r1 and mcp_calls == []
        r2 = await _core_say(brain, dev, conn, "d2", "Yes, move it from the kitchen to the hall.", voice=m.SpeakerVoice("voice"))
        assert r2 == "Okay, that's done." and mcp_calls == [{"from": "kitchen", "to": "hall"}]

    asyncio.run(run())
