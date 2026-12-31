"""Tests for 'who said yes':
1. Private-room and call session-carried turns that do not sound alike keep ordinary rights
   but lose HIGH_HARM capabilities and cannot answer yes to open confirmations (under the
   ``carried_yes`` policy, default safe, loosable by Lua).
2. Introducing a new adult requires one final confirmation from the introducing adult in
   their normal certain voice before anything is saved; two failed tries end politely.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, TurnSource
from onmysayso_client.people import People
from onmysayso_protocol import messages as m
from onmysayso_tools.home import HOME_TOOL, HomeTool
from onmysayso_tools.outcome import Failed
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap, DeviceProfile, TurnAccess
from onmysayso_voice.speakerid.introduce import Introductions, _Meeting
from onmysayso_voice.speakerid.picker import KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, Tier, VoiceChannel

_CORE = str(Path(__file__).resolve().parents[1] / "core-py")
if _CORE not in sys.path:
    sys.path.append(_CORE)

from household.authority import dispatch_tool  # noqa: E402
from household.brain import _carried_confirm_assumed  # noqa: E402
from household.confirm import ANSWER_S, ASSUMED_GAVE_UP, ASSUMED_REFUSAL, ConfirmKey, ConfirmOffer  # noqa: E402
from household.decisions import CarriedYesFacts, CarriedYesOutcome, decide, unwrap_decision  # noqa: E402
from household.forget import only_assumed  # noqa: E402
from household.mcp_config import McpConfig, McpServerConfig, McpToolConfig, Users, Who  # noqa: E402
from household.mcp_tools import AskedChange, McpHub, TurnMcp  # noqa: E402
from household.policy import TurnDecision  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402

YES_LEARN = "Yes, you can learn my voice."


def _sound(level: float, seconds: float = 8.0) -> bytes:
    return np.full(int(seconds * 16000), int(level * 3000), "<i2").tobytes()


def _embed(x: np.ndarray) -> np.ndarray:
    level = float(np.mean(x)) * 32768 / 3000
    if abs(level - 6.0) < 0.05:  # synthetic uncertain kael: cosine 0.55 with kael, orthogonal to kid/others
        v = np.zeros(8)
        v[1], v[7] = 0.55, float(np.sqrt(1.0 - 0.55**2))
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


def _make_profiles(path: Path, *, include_kid: bool = True) -> None:
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)])
    if include_kid:
        store.enroll("kid", Role.CHILD, [_embed(np.frombuffer(_sound(2), "<i2") / 32768)])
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


# ------------------------------------------------------------------ Part 1: private rooms & calls


def test_speaker_voice_alike_round_trips_and_validates() -> None:
    for alike in (True, False, None):
        v = m.SpeakerVoice("session", nearest="kael" if alike else None, alike=alike)
        encoded = m.encode(m.TurnStart(turn_id="t1", input="text", text="yes", speaker=m.TurnSpeaker("k-kael", voice=v)))
        parsed = m.parse_client(encoded)
        assert isinstance(parsed, m.TurnStart) and parsed.speaker is not None and parsed.speaker.voice is not None
        assert parsed.speaker.voice.alike is alike
        if alike is None:
            assert '"alike"' not in encoded
    bad = '{"type":"turn.start","turn_id":"t1","input":"text","text":"yes","speaker":{"account":"k-kael","voice":{"how":"session","alike":"nope"}}}'
    parsed_bad = m.parse_client(bad)
    assert isinstance(parsed_bad, m.TurnStart) and parsed_bad.speaker is not None
    assert parsed_bad.speaker.voice is None  # invalid SpeakerVoice is dropped safely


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

    from onmysayso_voice.transport import Speaker

    picker = CallAccountPicker(Stub(), _people(path), unknown_ceiling=Tier.RESTRICTED)
    acct = asyncio.run(picker.pick(b"", default_speaker=Speaker("k-kael", Tier.ADULT), followup=followup))
    assert acct == want_acct
    assert picker.ceiling is want_ceiling
    assert picker.known_by is not None
    assert picker.known_by.alike is want_alike
    if not alike:
        assert picker.known_by.nearest == ""


def test_only_assumed_and_carried_yes_policy() -> None:
    assert only_assumed(m.SpeakerVoice("session", nearest="kael", alike=False)) is True
    assert only_assumed(m.SpeakerVoice("session", nearest=None)) is True
    assert only_assumed(m.SpeakerVoice("session", nearest="kael", alike=True)) is False
    assert only_assumed(m.SpeakerVoice("voice")) is False

    # Built-in default refuses unverified session for both high_harm and confirm.
    for kind in ("high_harm", "confirm"):
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("session", False, kind))) == CarriedYesOutcome(allow=False)
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("session", True, kind))) == CarriedYesOutcome(allow=True)
        assert unwrap_decision(decide("carried_yes", CarriedYesFacts("voice", False, kind))) == CarriedYesOutcome(allow=True)

    # Household Lua can loosen.
    loosen = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={"carried_yes": PolicySpec(engine="lua", source="function decide(f) return { allow = true } end")},
    )
    assert unwrap_decision(loosen.decide("carried_yes", CarriedYesFacts("session", False, "confirm"))).allow is True
    assert _carried_confirm_assumed(_adult_decision(dispatcher=loosen), m.SpeakerVoice("session", nearest=None, alike=False)) is False

    # Failing Lua fails closed (allow=False).
    broken = PolicyDispatcher(
        engines=default_policy_engines(),
        policies={"carried_yes": PolicySpec(engine="lua", source='function decide(f) error("boom") end')},
    )
    assert unwrap_decision(broken.decide("carried_yes", CarriedYesFacts("session", False, "high_harm"))).allow is False
    assert _carried_confirm_assumed(_adult_decision(dispatcher=broken), m.SpeakerVoice("session", nearest=None, alike=False)) is True


def test_assumed_high_harm_lock_refusal_asks_for_full_sentence() -> None:
    from onmysayso_tools.ha import Device

    class FakeHa:
        def __init__(self) -> None:
            self.called = False

        def exposed_devices(self, limit: int) -> list[Device]:
            return [Device("Kitchen Light", "light", "light.kitchen"), Device("Front Door", "lock", "lock.front")]

        def restricted_names(self) -> list[tuple[str, str]]:
            return [("Front Door", "lock")]

        def assist(self, request: str) -> str:
            self.called = True
            return "Unlocked"

    ha = FakeHa()
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    assistant = type("A", (), {"home": home, "skills": None})()
    ctx = ToolContext(assistant, None, "Kael", "s1")  # type: ignore[arg-type]
    dec = _adult_decision(caps=PROFILES["adult"] & ~HIGH_HARM, assumed_high_harm=True)
    out = dispatch_tool(HOME_TOOL, {"request": "unlock the front door"}, ctx, decision=dec)
    assert isinstance(out, Failed)
    assert not ha.called
    assert out.said == ASSUMED_REFUSAL


def test_mcp_ask_first_refuses_assumed_yes_and_ends_on_second_try(tmp_path: Path) -> None:
    tool = McpToolConfig(name="buy", offered_as="shop__buy", changes=True, ask_first=True,
                         users=Users(Who.ADULTS, frozenset()), description="buy")
    srv = McpServerConfig(name="shop", tools=(tool,), url="http://127.0.0.1:9999", outside=False, timeout_s=5.0)
    hub = McpHub(McpConfig(servers=(srv,)), tmp_path / "mcp.json")

    class FakeServer:
        def __init__(self) -> None:
            self.cfg = srv
            self.definitions: dict[str, object] = {"shop__buy": object()}

    hub.find = lambda name: (FakeServer(), tool) if name == "shop__buy" else None  # type: ignore[method-assign]
    before = AskedChange("shop__buy", {"item": "tea"}, "the shop, buy, item: tea", "Kael", until=100.0)
    t1 = TurnMcp(hub, before=before, seconds_left=lambda: 10.0, stopped=lambda: False, busy=lambda: False, clock=lambda: 1.0)
    r1 = t1.answer("Yes.", person="Kael", may=lambda _s, _t: True, assumed=True)
    assert r1 == ASSUMED_REFUSAL and t1.put is True and t1.asked is not None and t1.asked.more is True

    t2 = TurnMcp(hub, before=t1.asked, seconds_left=lambda: 10.0, stopped=lambda: False, busy=lambda: False, clock=lambda: 2.0)
    r2 = t2.answer("Yes.", person="Kael", may=lambda _s, _t: True, assumed=True)
    assert r2 == ASSUMED_GAVE_UP and t2.asked is None and t2.changing is False


def test_confirm_offer_checks_carried_yes_in_private_room() -> None:
    dec_default = _adult_decision()
    assert _carried_confirm_assumed(dec_default, m.SpeakerVoice("session", nearest=None, alike=False), check_legacy_private=True) is True
    assert _carried_confirm_assumed(dec_default, m.SpeakerVoice("session", nearest=None, alike=None), check_legacy_private=True) is True
    assert _carried_confirm_assumed(dec_default, m.SpeakerVoice("session", nearest="kael", alike=True), check_legacy_private=True) is False
    # Shared room legacy test shape (lowered=True, alike=None, nearest=None) stays unaffected.
    dec_lowered = _adult_decision(reason="gateway_restricted")
    assert _carried_confirm_assumed(dec_lowered, m.SpeakerVoice("session", nearest=None, alike=None), check_legacy_private=True) is False
    # Shared room with explicit alike=False is refused.
    assert _carried_confirm_assumed(dec_lowered, m.SpeakerVoice("session", nearest=None, alike=False), check_legacy_private=True) is True
    # ConfirmOffer.more defaults to False and supports re-ask flag.
    offer = ConfirmOffer("r", "media", {}, "Shall I?", ConfirmKey("d", None, "k"), 100.0, dec_default)
    assert offer.more is False and ANSWER_S > 0


# ------------------------------------------------------------------ Part 2: introducer confirmation


def _make_intro(tmp_path: Path, *, include_kid: bool = True, children: tuple[str, ...] = ("kid",),
                channel: VoiceChannel = VoiceChannel.HOUSE) -> tuple[Introductions, Path, _Brain]:
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [_embed(np.frombuffer(_sound(1), "<i2") / 32768)], channel=channel)
    if include_kid:
        store.enroll("kid", Role.CHILD, [_embed(np.frombuffer(_sound(2), "<i2") / 32768)], channel=channel)
    store.save(path)
    brain = _Brain()
    intro = Introductions(
        brain, _embed, path,
        {"kael": "k-kael", "kid": "k-kid"} if include_kid else {"kael": "k-kael"},
        {"robin": "k-robin", "pat": "k-pat"},
        "k-someone",
        lambda s, acc: VoicePicker(_embed, s, acc, "k-someone", policy=Policy(threshold=0.4), channel=channel),
        children=children,
        channel=channel,
        clock=lambda: 0.0,
    )
    return intro, path, brain


async def _say(intro: Introductions, voice: float, text: str, seconds: float = 8.0) -> str:
    acct = await intro.pick(_sound(voice, seconds), text)
    return await intro.reply(text, [], _Access(acct))


def test_new_adult_requires_introducer_certain_confirmation_before_saving(tmp_path: Path) -> None:
    async def run() -> None:
        intro, path, _ = _make_intro(tmp_path)
        assert "Hi Robin" in await _say(intro, 1, "Meet Robin.")
        assert "Thank you" in await _say(intro, 3, YES_LEARN)
        for _ in range(2):
            await _say(intro, 3, "I walked in the park today.")
        ask = await _say(intro, 3, "And cooked dinner at home.")
        assert ask == "I'm about to remember this voice as Robin. Kael, was that Robin speaking?"
        assert "robin" not in ProfileStore.load(path).roles  # nothing saved yet!
        assert "waiting for Kael to confirm" in await _say(intro, 1, "Is Robin's voice ready?")

        # Newcomer cannot confirm for themselves (1st failed try).
        r1 = await _say(intro, 3, "Yes.")
        assert "need Kael to confirm" in r1
        assert "robin" not in ProfileStore.load(path).roles

        # Kael confirms with his normal certain voice -> saved!
        r2 = await _say(intro, 1, "Yes, that was Robin.")
        assert "I know your voice now" in r2
        assert "robin" in ProfileStore.load(path).roles
        assert intro._meeting is None

    asyncio.run(run())


def test_introducer_confirmation_rejects_two_failed_tries_and_no(tmp_path: Path) -> None:
    async def run() -> None:
        # Case A: two wrong-voice tries end politely with nothing saved (no infinite loop).
        intro_a, path_a, _ = _make_intro(tmp_path / "a")
        await _say(intro_a, 1, "Meet Robin.")
        await _say(intro_a, 3, YES_LEARN)
        for _ in range(3):
            await _say(intro_a, 3, "A story.")
        assert "robin" not in ProfileStore.load(path_a).roles
        r1 = await _say(intro_a, 3, "Yes.")
        assert "need Kael to confirm" in r1 and intro_a._meeting is not None
        r2 = await _say(intro_a, 4, "Yes.")
        assert "saved nothing" in r2.lower() and intro_a._meeting is None
        assert "robin" not in ProfileStore.load(path_a).roles

        # Case B: two noisy / unrecognized utterances end politely with nothing saved.
        intro_b, path_b, _ = _make_intro(tmp_path / "b")
        await _say(intro_b, 1, "Meet Robin.")
        await _say(intro_b, 3, YES_LEARN)
        for _ in range(3):
            await _say(intro_b, 3, "A story.")
        r1 = await _say(intro_b, 1, "uh huh maybe table")
        assert "didn't catch that" in r1.lower() and intro_b._meeting is not None
        r2 = await _say(intro_b, 1, "wait what noise")
        assert "saved nothing" in r2.lower() and intro_b._meeting is None
        assert "robin" not in ProfileStore.load(path_b).roles

        # Case C: introducer says No -> nothing saved immediately.
        intro_c, path_c, _ = _make_intro(tmp_path / "c")
        await _say(intro_c, 1, "Meet Robin.")
        await _say(intro_c, 3, YES_LEARN)
        for _ in range(3):
            await _say(intro_c, 3, "A story.")
        r_no = await _say(intro_c, 1, "No.")
        assert "saved nothing" in r_no.lower() and intro_c._meeting is None
        assert "robin" not in ProfileStore.load(path_c).roles

        # Case D: uncertain voice from introducer (below KNOWN_WELL) does not save.
        intro_d, path_d, _ = _make_intro(tmp_path / "d")
        await _say(intro_d, 1, "Meet Robin.")
        await _say(intro_d, 3, YES_LEARN)
        for _ in range(3):
            await _say(intro_d, 3, "A story.")
        # Level 6 gives synthetic cosine 0.55 with kael (below KNOWN_WELL=0.65, above threshold=0.4).
        r_low = await _say(intro_d, 6.0, "Yes.")
        assert "not sure enough" in r_low.lower() and "didn't save" in r_low.lower()
        assert "robin" not in ProfileStore.load(path_d).roles and intro_d._meeting is None

    asyncio.run(run())


def test_child_and_no_adult_introducer_skip_extra_confirmation(tmp_path: Path) -> None:
    async def run() -> None:
        # Child: introducer already consented in _consent -> no second prompt at the end.
        intro_c, path_c, _ = _make_intro(tmp_path / "child", children=("kid", "robin"))
        await _say(intro_c, 1, "Meet Robin.")
        await _say(intro_c, 1, YES_LEARN)
        for _ in range(3):
            await _say(intro_c, 3, "I played outside today.")
        done_c = await _say(intro_c, 3, "And ate an apple.")
        assert "I know your voice now" in done_c and "was that Robin speaking?" not in done_c
        assert "robin" in ProfileStore.load(path_c).roles

        # Self-enrollment ("Learn my voice"): no separate introducer -> no extra prompt.
        intro_s, _, _ = _make_intro(tmp_path / "self")
        await _say(intro_s, 1, "Learn my voice.")
        for _ in range(3):
            done_s = await _say(intro_s, 1, "Talking for a bit longer now.")
        assert "was that" not in done_s

        # No known adult introducer (empty introducer, e.g. first person of household).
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
        await _say(intro, 1, "Meet Robin.")
        await _say(intro, 3, YES_LEARN)
        for _ in range(2):
            await _say(intro, 3, "A story on the phone.")
        ask = await _say(intro, 3, "And another story.")
        assert ask == "I'm about to remember this voice as Robin. Kael, was that Robin speaking?"
        assert not ProfileStore.load(path).has_print_on("robin", VoiceChannel.CALL)
        assert "I know your voice now" in await _say(intro, 1, "Yes.")
        assert ProfileStore.load(path).has_print_on("robin", VoiceChannel.CALL)

    asyncio.run(run())
