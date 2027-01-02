"""Tests for introducing a brand-new name by voice ('Meet <name>') with default kind,
short voice-change window, confirmation rules, household settings, collision & daily limits,
shared voice file survival across satellites and restarts, core gateway enforcement, and admin removal.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, TurnSource
from onmysayso_client.people import People, people_section, voice_ceiling
from onmysayso_memory.memory import Event, Viewer
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap
from onmysayso_voice.speakerid.introduce import Introductions, _parse_change_kind, _parse_kind_answer, _too_similar_name
from onmysayso_voice.speakerid.picker import SavedVoices, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, Tier, VoiceChannel, _IntroducedVoice
from onmysayso_voice.transport import Speaker

_ROOT = Path(__file__).resolve().parents[1]
_CORE = str(_ROOT / "core-py")
if _CORE not in sys.path:
    sys.path.append(_CORE)
_ADMIN = str(_ROOT / "apps" / "household-admin" / "src")
if _ADMIN not in sys.path:
    sys.path.append(_ADMIN)

from household.brain import HouseholdBrain  # noqa: E402
from household.config import AttestedAccount, GatewayConfig, parse_config  # noqa: E402
from household.gateway import MAX_DYNAMIC_SLOTS, GatewayRegistry, is_voice_newcomer_account  # noqa: E402
from household_admin.classes import HOUSEHOLD, Means  # noqa: E402
from household_admin.live import RealLive  # noqa: E402
from household_admin.operations.people import people_list  # noqa: E402
from household_admin.store import Draft  # noqa: E402
from web_client.devices import Device  # noqa: E402

ALEX = 1.0
MAYA = 2.0
ROBIN = 3.0
SAM = 4.0
PAT = 5.0
TV = 6.0
YES = "Yes, you can learn my voice."
YES_CONF = "Yes, that was Robin."
WORDS = "I went for a long walk in the park today and then cooked dinner with fresh vegetables."


def _pcm(level: float, seconds: float = 8.0) -> bytes:
    return np.full(int(seconds * 16000), int(level * 3000), "<i2").tobytes()


def _embed(x: np.ndarray) -> np.ndarray:
    level = float(np.mean(x)) * 32768 / 3000
    low = max(0, min(6, int(level + 1e-3)))
    v = np.zeros(8, dtype=np.float32)
    frac = max(0.0, min(1.0, level - low))
    v[low], v[low + 1] = 1.0 - frac, frac
    return v


@dataclass(frozen=True)
class _Access:
    person: str


class _Brain:
    knows_voice_sessions = False
    voice_newcomers_can_manage = False

    def __init__(
        self,
        *,
        refuse_names: set[str] | None = None,
        check_status: str | None = None,
        forget_result: tuple[bool, str] = (True, "removed"),
        voice_newcomers_can_manage: bool = False,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self.refuse_names = set(refuse_names or ())
        self.check_status = check_status
        self.forget_result = forget_result
        self.checked_names: list[str] = []
        self.forgotten_accounts: list[tuple[str, str | None]] = []
        self.voice_newcomers_can_manage = voice_newcomers_can_manage

    async def check_voice_name(self, name: str) -> str | None:
        self.checked_names.append(name)
        if self.check_status is not None:
            return self.check_status
        if name in self.refuse_names:
            return "not_identified"
        return None

    async def forget_voice_account(self, account: str, *, by: str | None = None) -> tuple[bool, str]:
        self.forgotten_accounts.append((account, by))
        return self.forget_result

    async def reply(self, text: str, _history: list[dict[str, str]], access: Any, **_: Any) -> str:
        self.calls.append((access.person, text))
        return "from the core"


class _Rig:
    def __init__(
        self,
        tmp_path: Path,
        *,
        default_kind: Role = Role.ADULT,
        change_kind_s: float = 30.0,
        ask_kind: bool = False,
        max_new_per_day: int = 3,
        allow_new_names: bool = True,
        reserved_names: tuple[str, ...] = ("kitchen-hub",),
        channel: VoiceChannel = VoiceChannel.HOUSE,
        extra_accounts: dict[str, str] | None = None,
        extra_enroll: dict[str, tuple[Role, float]] | None = None,
        newcomers: dict[str, str] | None = None,
        brain: _Brain | None = None,
    ) -> None:
        self.profiles = tmp_path / "voices.npz"
        self.now = 100.0
        self.day = "2026-12-31"
        self.brain = brain if brain is not None else _Brain()
        self.accounts = {"alex": "k-alex", **(extra_accounts or {})}
        self.newcomers = dict(newcomers or {})
        store = ProfileStore()
        store.enroll("alex", Role.ADULT, [_embed(np.full(16000, int(ALEX * 3000), "<i2") / 32768)], channel=channel)
        for name, (role, lvl) in (extra_enroll or {}).items():
            store.enroll(name, role, [_embed(np.full(16000, int(lvl * 3000), "<i2") / 32768)], channel=channel)
        store.save(self.profiles)
        self.default_kind = default_kind
        self.change_kind_s = change_kind_s
        self.ask_kind = ask_kind
        self.max_new_per_day = max_new_per_day
        self.allow_new_names = allow_new_names
        self.reserved_names = reserved_names
        self.channel = channel
        self.device = self.make_device()

    def make_device(self, *, channel: VoiceChannel | None = None,
                    voice_newcomers_can_manage: bool | None = None) -> Introductions:
        ch = self.channel if channel is None else channel

        def maker(store: ProfileStore, accounts: dict[str, str]) -> VoicePicker:
            return VoicePicker(
                _embed, store, accounts, "k-someone",
                policy=Policy(threshold=0.4, margin=0.05),
                channel=ch, clock=lambda: self.now,
            )

        return Introductions(
            self.brain, _embed, self.profiles, self.accounts, self.newcomers, "k-someone", maker,
            channel=ch,
            default_kind=self.default_kind,
            change_kind_s=self.change_kind_s,
            ask_kind=self.ask_kind,
            max_new_per_day=self.max_new_per_day,
            allow_new_names=self.allow_new_names,
            reserved_names=self.reserved_names,
            voice_newcomers_can_manage=voice_newcomers_can_manage,
            today=lambda: self.day,
            wall_clock=lambda: 1798750000.0 + self.now,
            clock=lambda: self.now,
        )

    async def say(self, who: float, text: str, seconds: float = 8.0, *, device: Introductions | None = None) -> str:
        dev = self.device if device is None else device
        acct = await dev.pick(_pcm(who, seconds), text)
        return await dev.reply(text, [], _Access(acct))

    async def enroll_new(self, name: str, who: float, *, introducer: float = ALEX, confirm: bool = True,
                         kind_answer: str | None = None) -> list[str]:
        replies = [await self.say(introducer, f"Meet {name}.")]
        if kind_answer is not None:
            replies.append(await self.say(introducer, kind_answer))
        if self.default_kind is Role.CHILD and kind_answer is None:
            replies.append(await self.say(introducer, f"Yes, you can learn {name}'s voice."))
        else:
            replies.append(await self.say(who, YES))
        for _ in range(4):
            r = await self.say(who, WORDS, 8.0)
            replies.append(r)
            if "about to remember" in r or "I know your voice now" in r:
                break
        if confirm and any("about to remember" in r for r in replies[-1:]):
            replies.append(await self.say(introducer, f"Yes, that was {name}."))
        return replies


def test_meet_new_name_announces_default_once_and_survives_restart_and_sharing(tmp_path: Path) -> None:
    rig = _Rig(tmp_path)

    async def run() -> None:
        replies = await rig.enroll_new("Robin", ROBIN)
        final = replies[-1]
        assert "I'm treating Robin as an adult" in final
        assert "without sensitive things" in final
        assert "teen" in final and "child" in final

        # Asking status does NOT repeat the default-kind announcement (said once).
        status = await rig.say(ALEX, "Is Robin's voice done?")
        assert "treating Robin" not in status
        assert "finished learning" in status or "already know" in status

        # Persisted metadata in ProfileStore with a unique random-suffixed account.
        store = ProfileStore.load(rig.profiles)
        assert store.roles["robin"] is Role.ADULT
        robin_acct = store.introduced["robin"].account
        assert re.fullmatch(r"voice-robin-[0-9a-f]{8}", robin_acct)
        assert store.introduced["robin"].by == "alex"

        # Survives restart (fresh Introductions instance reading the same voices.npz).
        restarted = rig.make_device()
        assert await restarted.pick(_pcm(ROBIN), "hello") == robin_acct

        # Shared across another satellite using the same voice file via SavedVoices + CeilingPicker.
        people = People(rig.profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
        saved = SavedVoices(
            rig.profiles, {"alex": "k-alex"}, "k-someone",
            lambda s, a: VoicePicker(_embed, s, a, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        )
        cp = CeilingPicker(saved, people, private=False, unknown_ceiling=Tier.RESTRICTED, turn_source=lambda: TurnSource.WAKE)
        assert await cp.pick(_pcm(ROBIN)) == robin_acct
        assert cp.ceiling is Tier.ADULT

    asyncio.run(run())


def test_change_kind_window_boundaries_and_who_may_change(tmp_path: Path) -> None:
    rig = _Rig(
        tmp_path,
        change_kind_s=30.0,
        extra_accounts={"maya": "k-maya"},
        extra_enroll={"maya": (Role.ADULT, MAYA)},
    )

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT

        # Newcomer inside window -> refused.
        refused_new = await rig.say(ROBIN, "Change me to a child.")
        assert "from the core" in refused_new or "can't" in refused_new.lower()
        refused_new2 = await rig.say(ROBIN, "Change Robin to a child.")
        assert "can't change your own" in refused_new2
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT

        # TV / stranger inside window -> refused.
        refused_tv = await rig.say(TV, "Change that to a child.")
        assert "admin page" in refused_tv and "confirm" in refused_tv
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT

        # Another adult (not the introducer) inside window -> asks for confirmation once, does not change immediately.
        other_adult = await rig.say(MAYA, "Change Robin to a teen.")
        assert "needs confirmation" in other_adult and "Maya" in other_adult
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT
        # Cancel Maya's pending confirmation.
        assert "kept Robin" in await rig.say(MAYA, "No.")

        # Just under the 30s window limit -> introducer changes immediately!
        rig.now += 29.9
        changed = await rig.say(ALEX, "Change that to a child.")
        assert "treating Robin as a child now" in changed
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD

        # Another immediate wording ("make Robin a teen") still inside window -> works.
        changed2 = await rig.say(ALEX, "Make Robin a teen.")
        assert "treating Robin as a teen now" in changed2
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.TEEN

        # Leftover words must NOT act.
        leftover = await rig.say(ALEX, "Change Robin to a child and turn off the lights.")
        assert leftover == "from the core"
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.TEEN

        # Just past the 30s window limit -> even the introducer now needs confirmation once!
        rig.now += 0.2  # total 30.1s since announcement
        late = await rig.say(ALEX, "Change Robin to a child.")
        assert "needs confirmation" in late and "admin page" in late
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.TEEN

        # Unclear / TV voice cannot confirm Alex's pending change.
        deny_tv = await rig.say(TV, "Yes, change Robin to a child.")
        assert "need Alex" in deny_tv
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.TEEN

        # Alex confirms with normal certain voice -> updated!
        done = await rig.say(ALEX, "Yes, change Robin to a child.")
        assert "treating Robin as a child now" in done
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD

    asyncio.run(run())


def test_change_kind_s_zero_disables_immediate_window(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, change_kind_s=0.0)

    async def run() -> None:
        replies = await rig.enroll_new("Robin", ROBIN)
        assert "Say change that" not in replies[-1]
        late = await rig.say(ALEX, "Change Robin to a child.")
        assert "needs confirmation" in late
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT

    asyncio.run(run())


def test_default_kind_child_requires_introducer_consent_and_announces_choices(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, default_kind=Role.CHILD)

    async def run() -> None:
        start = await rig.say(ALEX, "Meet Robin.")
        assert "Alex, if I may learn Robin's voice" in start
        # Newcomer cannot self-consent when default kind has consent_by_introducer.
        reject = await rig.say(ROBIN, YES)
        assert "Alex, if I may learn Robin's voice" in reject
        # Introducer consents.
        assert "ask a few questions" in await rig.say(ALEX, "Yes, you can learn Robin's voice.")
        final = ""
        for _ in range(4):
            final = await rig.say(ROBIN, WORDS, 8.0)
            if "I know your voice now" in final:
                break
        assert "I'm treating Robin as a child." in final
        assert "an adult or a teen" in final
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD

    asyncio.run(run())


def test_ask_kind_asks_introducer_and_refuses_newcomer(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, ask_kind=True)

    async def run() -> None:
        start = await rig.say(ALEX, "Meet Robin.")
        assert "is Robin an adult, a teen or a child?" in start
        # Newcomer or TV cannot pick the kind.
        assert "need Alex" in await rig.say(ROBIN, "An adult.")
        assert "need Alex" in await rig.say(TV, "An adult.")
        # Introducer picks "a child" -> introducer consent protection applies!
        picked = await rig.say(ALEX, "A child.")
        assert "Alex, if I may learn Robin's voice" in picked
        assert "ask a few questions" in await rig.say(ALEX, "Yes, you can learn Robin's voice.")
        final = ""
        for _ in range(4):
            final = await rig.say(ROBIN, WORDS, 8.0)
            if "I know your voice now" in final:
                break
        assert "I'm treating Robin as a child." in final
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD

    asyncio.run(run())


def test_name_collisions_and_too_similar_names(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, reserved_names=("kitchen",))

    async def run() -> None:
        # Too similar to existing enrolled name "alex" (edit distance 1: "alix").
        sim = await rig.say(ALEX, "Meet Alix.")
        assert "sounds a lot like Alex" in sim
        assert rig.device._meeting is None

        # Exact collision with reserved device name.
        dev_col = await rig.say(ALEX, "Meet Kitchen.")
        assert "already have a person, device or account" in dev_col
        assert rig.device._meeting is None

        # Exact collision with existing reserved prefix.
        assert _too_similar_name("robyn", ["robin"]) == "robin"
        assert _too_similar_name("robin", ["alex"]) is None

    asyncio.run(run())


def test_daily_limit_just_under_past_and_survives_forget_and_next_day(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, max_new_per_day=2)

    async def run() -> None:
        # 1st (under limit)
        await rig.enroll_new("Robin", ROBIN)
        assert "robin" in ProfileStore.load(rig.profiles).roles

        # Forget Robin -> MUST NOT free up today's daily limit slot.
        assert "deletes what I learned" in await rig.say(ALEX, "Forget Robin.")
        assert "no longer know Robin" in await rig.say(ALEX, "Yes, delete Robin's voice.")
        store = ProfileStore.load(rig.profiles)
        assert "robin" not in store.roles and "robin" not in store.introduced
        assert store.added_on(rig.day) == 1

        # 2nd (just at limit: 2 of 2) -> allowed!
        await rig.enroll_new("Sam", SAM)
        assert "sam" in ProfileStore.load(rig.profiles).roles

        # 3rd (past limit: 3rd attempt when limit is 2) -> refused!
        blocked = await rig.say(ALEX, "Meet Pat.")
        assert "limit of 2" in blocked and "admin page" in blocked
        assert "pat" not in ProfileStore.load(rig.profiles).roles

        # Next day -> limit resets!
        rig.day = "2027-01-01"
        started = await rig.say(ALEX, "Meet Pat.")
        assert "Hi Pat" in started

    asyncio.run(run())


def test_max_new_per_day_zero_disables_voice_additions(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, max_new_per_day=0)

    async def run() -> None:
        reply = await rig.say(ALEX, "Meet Robin.")
        assert "turned off" in reply and "admin page" in reply

    asyncio.run(run())


def test_parsers_account_for_every_word() -> None:
    assert _parse_change_kind("Change Robin to a child.") == ("robin", Role.CHILD)
    assert _parse_change_kind("make Robin a teen") == ("robin", Role.TEEN)
    assert _parse_change_kind("change that to a child") == (None, Role.CHILD)
    assert _parse_change_kind("actually, treat them as an adult please") == (None, Role.ADULT)
    # Leftover words MUST return None.
    assert _parse_change_kind("change Robin to a child tomorrow") is None
    assert _parse_change_kind("make Robin a teen and set a timer") is None
    assert _parse_change_kind("change Robin to a child?") is None
    assert _parse_kind_answer("an adult") is Role.ADULT
    assert _parse_kind_answer("she is a teen") is Role.TEEN
    assert _parse_kind_answer("a child please") is Role.CHILD
    assert _parse_kind_answer("a child maybe tomorrow") is None


def test_core_gateway_never_grants_high_harm_and_blocks_collisions() -> None:
    # Even when household grants attested_adult_caps="all", a voice-introduced person NEVER gets HIGH_HARM.
    cfg = GatewayConfig(attested_adult_caps="all", allow_voice_newcomers=True, voice_newcomer_default_kind="adult")
    reg = GatewayRegistry(
        {"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")},
        cfg,
        reserved_people=("Maya",),
        reserved_devices=("kitchen",),
    )
    # Un-suffixed legacy account is refused outright.
    assert is_voice_newcomer_account("voice-robin") is None
    assert reg.identify("voice-robin", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]

    ev = reg.identify("voice-robin-a1b2c3d4", score=0.9, method="voice")
    assert ev is not None and ev.state == "identified"
    view = reg.view_for("voice-robin-a1b2c3d4")
    # Without a core-side introduction record, dynamic newcomer slots stay restricted ("unknown") and are nobody: no name, no memory.
    assert view.person is None
    assert view.ceiling == "unknown"
    assert (view.caps & HIGH_HARM) == Cap.NONE
    assert view.caps == PROFILES["unknown"]

    # Configured capability grant restricts dynamic newcomer slots before masking HIGH_HARM.
    cfg_restricted = GatewayConfig(attested_adult_caps=("LOCAL_ANSWER",), allow_voice_newcomers=True)
    reg_restricted = GatewayRegistry({"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")}, cfg_restricted)
    assert reg_restricted.identify("voice-robin-a1b2c3d4", score=0.9, method="voice").state == "identified"  # type: ignore[union-attr]
    assert reg_restricted.view_for("voice-robin-a1b2c3d4").caps == Cap.LOCAL_ANSWER

    # Collision with existing person or device is refused.
    assert reg.identify("voice-maya-a1b2c3d4", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]
    assert reg.identify("voice-kitchen-a1b2c3d4", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]
    # Disabled setting refuses voice-introduced accounts.
    cfg_off = GatewayConfig(attested_adult_caps="all", allow_voice_newcomers=False)
    reg_off = GatewayRegistry({"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")}, cfg_off)
    assert reg_off.identify("voice-robin-a1b2c3d4", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]

    # Default kind configured as "child" also keeps dynamic slots restricted ("unknown").
    cfg_child = GatewayConfig(voice_newcomer_default_kind="child")
    reg_child = GatewayRegistry({"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")}, cfg_child)
    assert reg_child.identify("voice-robin-a1b2c3d4", score=0.9, method="voice").state == "identified"  # type: ignore[union-attr]
    assert reg_child.view_for("voice-robin-a1b2c3d4").ceiling == "unknown"

    # Bounded dynamic slots per connection (just under and at limit).
    reg_cap = GatewayRegistry({"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")}, cfg)
    for i in range(MAX_DYNAMIC_SLOTS):
        acct = f"voice-p{chr(ord('a') + i // 26)}{chr(ord('a') + i % 26)}x-{i:08x}"
        if i == MAX_DYNAMIC_SLOTS - 1:
            assert reg_cap.identify(acct, score=0.9, method="voice").state == "identified"  # type: ignore[union-attr]
        else:
            reg_cap.identify(acct, score=0.9, method="voice")
    assert reg_cap.identify("voice-overflow-deadbeef", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]


def test_call_channel_uses_voice_introduced_account_and_role(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, channel=VoiceChannel.CALL)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        assert "treating Robin as a child now" in await rig.say(ALEX, "Change Robin to a child.")
        people = People(rig.profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
        saved = SavedVoices(
            rig.profiles, {"alex": "k-alex"}, "k-someone",
            lambda s, a: VoicePicker(_embed, s, a, "k-someone", policy=Policy(threshold=0.4, margin=0.05), channel=VoiceChannel.CALL),
        )
        cp = CallAccountPicker(saved, people, unknown_ceiling=Tier.RESTRICTED)
        picked = await cp.pick(_pcm(ROBIN), default_speaker=Speaker("k-alex", Tier.ADULT))
        assert picked == ProfileStore.load(rig.profiles).introduced["robin"].account
        assert re.fullmatch(r"voice-robin-[0-9a-f]{8}", picked)
        assert cp.ceiling is Tier.RESTRICTED

    asyncio.run(run())


def test_admin_lists_and_forgets_voice_introduced_person(tmp_path: Path) -> None:
    rig = _Rig(tmp_path)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)

    asyncio.run(run())
    sat_toml = (
        f'[device]\nhost = "127.0.0.1"\n'
        f'[room]\nname = "kitchen"\nkind = "shared"\naccount = "k-someone"\n'
        f'[core]\nurl = "ws://127.0.0.1:8765"\ndevice_id = "kitchen-sat"\ntoken_env = "T"\n'
        f'[stt]\nhost = "127.0.0.1"\nport = 10300\n'
        f'[tts]\nhost = "127.0.0.1"\nport = 10200\n'
        f'[people]\nprofiles = "{rig.profiles}"\nunknown = "k-someone"\naccounts = {{ alex = "k-alex" }}\n'
    )
    errors: list[str] = []
    parsed_people = people_section(tomllib.loads(sat_toml)["people"], errors)
    assert errors == []
    assert parsed_people.default_kind == "adult"
    assert parsed_people.change_kind_s == 30.0
    assert parsed_people.ask_kind is False
    assert parsed_people.max_new_per_day == 3
    robin_acct = ProfileStore.load(rig.profiles).introduced["robin"].account
    assert voice_ceiling(parsed_people, Tier.RESTRICTED, robin_acct, {"robin": Role.CHILD},
                         recognized=True, introduced={"robin": robin_acct}) is Tier.RESTRICTED

    from household.config import parse_config

    household = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:8080", "model": "local"},
        "ha": {"url": "http://127.0.0.1:8123", "token": "tok", "dry_run": True},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                "k-alex": {"person": "Alex", "ceiling": "adult"},
            },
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
    assert robin_row["voice_introduced"] is True
    assert robin_row["role"] == "adult"
    assert robin_row["voices"] == [{"satellite": "kitchen-sat", "voice": "robin"}]
    assert all(not r["allowed"] for r in robin_row["rights"] if r["sensitive"])
    assert listing["pending_clear"] == []

    # Admin deletes a voice-introduced print immediately and keeps only the account name in still-to-clear.
    live.forget_voice("kitchen-sat", "robin")
    store = ProfileStore.load(rig.profiles)
    assert "robin" not in store.roles and "robin" not in store.introduced
    from onmysayso_voice.speakerid.policy import load_pending_clear, pending_clear_path

    sidecar = pending_clear_path(rig.profiles)
    raw_sidecar = json.loads(sidecar.read_text(encoding="utf-8"))
    assert raw_sidecar == {robin_acct: "pending"}
    assert "robin" not in json.dumps(list(raw_sidecar.values()))
    listing_after = people_list(ctx, {})  # type: ignore[arg-type]
    assert not any(p["name"] == "Robin" for p in listing_after["people"])
    assert listing_after["pending_clear"] == [
        {
            "satellite": "Kitchen",
            "account": robin_acct,
            "reason": "pending",
            "says": listing_after["pending_clear"][0]["says"],
        }
    ]
    assert "Waiting to clear" in listing_after["pending_clear"][0]["says"]

    # When a store cannot clear, the admin page says so plainly.
    from onmysayso_voice.speakerid.policy import record_pending_clear

    record_pending_clear(rig.profiles, robin_acct, "unsupported_store")
    assert load_pending_clear(rig.profiles) == {robin_acct: "unsupported_store"}
    listing_unsup = people_list(ctx, {})  # type: ignore[arg-type]
    assert listing_unsup["pending_clear"][0]["reason"] == "unsupported_store"
    assert "cannot clear" in listing_unsup["pending_clear"][0]["says"].lower()

    # Remote satellite without a local voice file never advises a nonexistent `forget` command.
    from household_admin.store import Refused

    with pytest.raises(Refused) as exc_info:
        live.forget_voice("missing-sat", "robin")
    assert exc_info.value.code == "not_here"
    assert "`forget`" not in (exc_info.value.hint or "")
    assert "command" not in (exc_info.value.hint or "").lower()
    assert "forget robin" in (exc_info.value.hint or "").lower()


# ================================================================================================
# Round 2 regression tests (P1 1-3, P2 4-6, and all 10 surviving mutants)
# ================================================================================================


def test_p1_1_introduced_voice_never_gets_configured_account_in_second_room(tmp_path: Path) -> None:
    rig_a = _Rig(tmp_path)

    async def run() -> None:
        await rig_a.enroll_new("Robin", ROBIN)
        assert "robin" in ProfileStore.load(rig_a.profiles).introduced

        # Room B shares the same voice file and has "robin" prepared in its newcomers (and accounts).
        room_b_people = People(
            rig_a.profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0,
            newcomers={"robin": "b-robin"},
        )
        saved_b = SavedVoices(
            rig_a.profiles, {"alex": "k-alex", "robin": "b-robin"}, "k-someone",
            lambda s, a: VoicePicker(_embed, s, a, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        )
        cp_b = CeilingPicker(saved_b, room_b_people, private=False, unknown_ceiling=Tier.RESTRICTED,
                             turn_source=lambda: TurnSource.WAKE)
        assert await cp_b.pick(_pcm(ROBIN)) == "k-someone"
        assert cp_b.ceiling is Tier.RESTRICTED

        # Introductions in Room B also refuses to link Robin to its configured newcomer account.
        room_b_rig = _Rig.__new__(_Rig)
        room_b_rig.profiles = rig_a.profiles
        room_b_rig.now = 200.0
        room_b_rig.day = rig_a.day
        room_b_rig.brain = _Brain()
        room_b_rig.accounts = {"alex": "k-alex"}
        room_b_rig.newcomers = {"robin": "b-robin"}
        room_b_rig.default_kind = Role.ADULT
        room_b_rig.change_kind_s = 30.0
        room_b_rig.ask_kind = False
        room_b_rig.max_new_per_day = 3
        room_b_rig.allow_new_names = True
        room_b_rig.reserved_names = ()
        room_b_rig.channel = VoiceChannel.HOUSE
        room_b_dev = room_b_rig.make_device()
        reply = await room_b_rig.say(ALEX, "Meet Robin.", device=room_b_dev)
        assert "already introduced by voice" in reply
        assert room_b_dev._meeting is None

    asyncio.run(run())


def test_p1_2_unique_account_per_introduction_and_forget_removes_memory(tmp_path: Path) -> None:
    from onmysayso_voice.speakerid.policy import load_pending_clear, pending_clear_path

    brain = _Brain(forget_result=(True, "removed"))
    rig = _Rig(tmp_path, brain=brain)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        acct1 = ProfileStore.load(rig.profiles).introduced["robin"].account
        assert re.fullmatch(r"voice-robin-[0-9a-f]{8}", acct1)

        # Forget Robin deletes the print immediately, asks the core to forget acct1, and tells the truth about hidden memories.
        assert "deletes what I learned" in await rig.say(ALEX, "Forget Robin.")
        forget_reply = await rig.say(ALEX, "Yes, delete Robin's voice.")
        assert "no longer know Robin" in forget_reply
        assert "hidden from use" in forget_reply
        assert "not erased from the memory file" in forget_reply
        assert "I also removed" not in forget_reply
        assert brain.forgotten_accounts == [(acct1, "k-alex")]
        assert not pending_clear_path(rig.profiles).exists()

        # Re-introducing Robin gets a brand-new account.
        await rig.enroll_new("Robin", ROBIN)
        acct2 = ProfileStore.load(rig.profiles).introduced["robin"].account
        assert re.fullmatch(r"voice-robin-[0-9a-f]{8}", acct2)
        assert acct2 != acct1

        # When the core store cannot clear memories (or is unreachable / refuses), the print IS STILL deleted right away,
        # the reply says plainly what stays and why, and only the account name is kept in the still-to-clear sidecar.
        expected_pending: dict[str, str] = {}
        day_n = 1
        for fail_result, expected_reason, expected_phrase in (
            ((False, "unsupported_store"), "unsupported_store", "memory store cannot clear"),
            ((False, "core_down"), "core_down", "couldn't reach the core"),
            ((False, "refused"), "refused", "didn't allow clearing"),
        ):
            brain.forget_result = fail_result
            assert "deletes what I learned" in await rig.say(ALEX, "Forget Robin.")
            stays_reply = await rig.say(ALEX, "Yes, delete Robin's voice.")
            assert "no longer know Robin" in stays_reply
            assert expected_phrase in stays_reply
            assert "memories, marked moments, alarms, reminders, and open-connection histories stay on the core" in stays_reply
            assert "only the account name" in stays_reply.lower()
            store_after = ProfileStore.load(rig.profiles)
            assert "robin" not in store_after.roles and "robin" not in store_after.introduced
            expected_pending[acct2] = expected_reason
            assert load_pending_clear(rig.profiles) == expected_pending
            raw_sidecar = json.loads(pending_clear_path(rig.profiles).read_text(encoding="utf-8"))
            assert set(raw_sidecar) == set(expected_pending)
            assert "alex" not in json.dumps(raw_sidecar).lower()
            day_n += 1
            rig.day = f"2026-12-{day_n:02d}"
            await rig.enroll_new("Robin", ROBIN)
            acct2 = ProfileStore.load(rig.profiles).introduced["robin"].account

        # When the forget call raises, the print IS deleted right away and only the account name stays to retry.
        orig_forget = brain.forget_voice_account

        async def boom(account: str, *, by: str | None = None) -> tuple[bool, str]:
            raise RuntimeError("boom")

        brain.forget_voice_account = boom  # type: ignore[method-assign]
        assert "deletes what I learned" in await rig.say(ALEX, "Forget Robin.")
        err_reply = await rig.say(ALEX, "Yes, delete Robin's voice.")
        assert "no longer know Robin" in err_reply
        assert "couldn't reach the core" in err_reply
        assert "robin" not in ProfileStore.load(rig.profiles).roles
        expected_pending[acct2] = "core_down"
        assert load_pending_clear(rig.profiles) == expected_pending

        # When the core is reachable again, an authorized adult turn retries and clears every pending account.
        brain.forget_voice_account = orig_forget  # type: ignore[method-assign]
        brain.forget_result = (True, "removed")
        brain.forgotten_accounts.clear()
        rig.device._retry_clear_at = None
        await rig.say(ALEX, "What time is it?")
        assert rig.device._retry_clear_task is not None
        await rig.device._retry_clear_task
        assert not pending_clear_path(rig.profiles).exists()
        assert set(expected_pending).issubset({a for a, _ in brain.forgotten_accounts})

        # When the brain has no forget_voice_account method at all, the print is STILL deleted right away.
        class _NoForgetBrain:
            voice_newcomers_can_manage = False

            async def reply(self, text: str, history: list[dict[str, str]], access: Any, **kwargs: Any) -> str:
                return "ok"

        no_forget_rig = _Rig(tmp_path / "no-forget", brain=_NoForgetBrain())
        await no_forget_rig.enroll_new("Robin", ROBIN)
        nf_acct = ProfileStore.load(no_forget_rig.profiles).introduced["robin"].account
        assert "deletes what I learned" in await no_forget_rig.say(ALEX, "Forget Robin.")
        nf_reply = await no_forget_rig.say(ALEX, "Yes, delete Robin's voice.")
        assert "no longer know Robin" in nf_reply
        assert "cannot ask the core to clear them" in nf_reply
        assert "robin" not in ProfileStore.load(no_forget_rig.profiles).roles
        assert load_pending_clear(no_forget_rig.profiles) == {nf_acct: "no_forget_method"}

    asyncio.run(run())


def test_p1_2_core_speaker_forget_and_memory_isolation(tmp_path: Path) -> None:
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "gateway": {"allow_voice_newcomers": True},
        "devices": [
            {
                "device_id": "kitchen-sat",
                "token_sha256": "a" * 64,
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    "k-alex": {"person": "Alex", "ceiling": "adult"},
                    "k-child": {"person": "Kid", "ceiling": "child"},
                    "k-someone": {"person": "Unknown", "ceiling": "unknown"},
                },
            },
            {
                "device_id": "plain-sat",
                "token_sha256": "b" * 64,
                "user": "Alex",
                "ceiling": "adult",
                "gateway": False,
            },
        ],
    }
    cfg = parse_config(raw)
    core = HouseholdBrain(cfg)
    sent: list[Any] = []

    class _Conn:
        room = "kitchen"

        async def send_msg(self, msg: Any) -> None:
            sent.append(msg)

        async def error(self, code: str, message: str, *, turn_id: str | None = None) -> None:
            sent.append(("error", code, message, turn_id))

    dev = Device(device_id="kitchen-sat", gateway=True)
    plain_dev = Device(device_id="plain-sat", gateway=False)
    conn = _Conn()
    conn_other = _Conn()
    acct1 = "voice-robin-11111111"
    acct2 = "voice-robin-22222222"

    async def run() -> None:
        from household.brain import ConnectionHistory, _HistoryKey
        from household.marked_moments import RecentTurn

        # Store memories for acct1, acct2, and k-alex/alex in both LogMemory and the in-process window.
        assert core._memory_policy is not None and core._log_memory is not None
        core._memory_policy.append(Event(session_id="s1", said_by=acct1, kind="remember", text="my clinic visit is on Friday"))
        core._memory_policy.append(Event(session_id="s1", said_by=acct2, kind="remember", text="my piano lesson is Tuesday"))
        core._memory_policy.append(Event(session_id="s1", said_by="alex", kind="remember", text="alex dentist is Monday"))
        core._memory_policy.append(Event(session_id="s1", said_by=acct1, kind="utterance", text="temp window note for robin1", no_store=True))
        core._memory_policy.append(Event(session_id="s1", said_by=acct2, kind="utterance", text="temp window note for robin2", no_store=True))
        core._memory_policy.flush()
        assert "clinic visit" in core._log_memory.profile(Viewer(acct1, local=True))
        # A second Robin with a fresh account NEVER sees acct1's memory.
        assert "clinic visit" not in core._log_memory.profile(Viewer(acct2, local=True))
        assert "piano lesson" in core._log_memory.profile(Viewer(acct2, local=True))

        # Record marked moments and recent turns for acct1, acct2, and alex.
        for who, text in ((acct1, "robin one private remark"), (acct2, "robin two remark"), ("alex", "alex remark")):
            core._marked_moments.record(RecentTurn(
                ts=core._marked_moments.now_iso(), at=core._marked_moments.monotonic(),
                place="home", device_id="kitchen-sat", room="kitchen", person=who, mode="normal",
                heard=text, reply="ok", tools=(), via="model", outcome="complete", addressed=None, tainted=False,
                voice_known=True, may_leave_house=False, satellite="room_speaker", turn_input="voice",
            ))
            assert core._marked_moments.save(
                device_id="kitchen-sat", place="home", room="kitchen", person=who,
                role="adult", note=f"wrong for {who}", include_words=True, daily_limit=10,
                satellite="room_speaker", may_leave_house=False,
            ) is not None

        # Set alarms and reminders for acct1, acct2, and alex.
        a1 = core._sched.set_entry("kitchen-sat", kind="alarm", due_epoch=9_999_999_000.0, label="robin1 alarm", owner=acct1, wall_time="07:00")
        r1 = core._sched.set_entry("kitchen-sat", kind="reminder", due_epoch=9_999_999_100.0, label="robin1 reminder", owner=acct1)
        a2 = core._sched.set_entry("kitchen-sat", kind="alarm", due_epoch=9_999_999_000.0, label="robin2 alarm", owner=acct2, wall_time="08:00")
        aa = core._sched.set_entry("kitchen-sat", kind="alarm", due_epoch=9_999_999_000.0, label="alex alarm", owner="alex", wall_time="09:00")
        assert a1 > 0 and r1 > 0 and a2 > 0 and aa > 0

        # Non-gateway device cannot send speaker.remove.
        await core.on_speaker_message(plain_dev, _Conn(), m.SpeakerRemove(account=acct1))
        assert sent[-1][0] == "error" and sent[-1][1] == "bad_message"

        # Unidentified gateway connection cannot remove.
        await core.on_speaker_message(dev, conn, m.SpeakerRemove(account=acct1))
        assert sent[-1] == m.SpeakerRemoved(account=acct1, removed=False, reason="refused")

        # Child gateway connection cannot remove.
        child_conn = _Conn()
        await core.on_speaker_message(dev, child_conn, m.SpeakerIdentify(account="k-child", method="voice", score=0.9))
        await core.on_speaker_message(dev, child_conn, m.SpeakerRemove(account=acct1))
        assert sent[-1] == m.SpeakerRemoved(account=acct1, removed=False, reason="refused")

        # Another voice-introduced adult cannot remove when voice_newcomers_can_manage is False.
        await core.on_speaker_message(dev, conn_other, m.SpeakerIdentify(account=acct2, method="voice", score=0.9))
        await core.on_speaker_message(dev, conn_other, m.SpeakerRemove(account=acct1))
        assert sent[-1] == m.SpeakerRemoved(account=acct1, removed=False, reason="refused")

        # Smoke connection cannot remove even as an adult.
        smoke_conn = _Conn()
        smoke_state = core._conn_state(dev, smoke_conn)
        smoke_state.smoke = True
        await core.on_speaker_message(dev, smoke_conn, m.SpeakerIdentify(account="k-alex", method="voice", score=0.9))
        await core.on_speaker_message(dev, smoke_conn, m.SpeakerRemove(account=acct1))
        assert sent[-1] == m.SpeakerRemoved(account=acct1, removed=False, reason="refused")

        # Open a second connection holding acct1's slot, identity, and conversation history (plus k-alex's history).
        robin_conn = _Conn()
        await core.on_speaker_message(dev, robin_conn, m.SpeakerIdentify(account=acct1, method="voice", score=0.9))
        robin_state = core._conn_state(dev, robin_conn)
        hk1 = _HistoryKey(slot=acct1, zone=None, level="adult")
        hka = _HistoryKey(slot="k-alex", zone=None, level="adult")
        from household.memory_view import HistoryTurn

        h1 = ConnectionHistory()
        h1.add(HistoryTurn(user_text="my clinic is on friday", reply_text="noted", said_by=acct1, visibility="person", no_store=False, guest=False))
        ha = ConnectionHistory()
        ha.add(HistoryTurn(user_text="alex note", reply_text="noted", said_by="alex", visibility="person", no_store=False, guest=False))
        robin_state.histories[hk1] = h1
        robin_state.histories[hka] = ha

        # Identify configured adult on sender conn, then refuse SpeakerRemove for a configured account.
        await core.on_speaker_message(dev, conn, m.SpeakerIdentify(account="k-alex", method="voice", score=0.9))
        await core.on_speaker_message(dev, conn, m.SpeakerRemove(account="k-alex"))
        assert sent[-1] == m.SpeakerRemoved(account="k-alex", removed=False, reason="refused")

        # Lowered/uncertain adult (sure_who=False) cannot remove.
        conn_state = core._conn_state(dev, conn)
        conn_state.sure_who = False
        await core.on_speaker_message(dev, conn, m.SpeakerRemove(account=acct1))
        assert sent[-1] == m.SpeakerRemoved(account=acct1, removed=False, reason="refused")
        conn_state.sure_who = True

        # SpeakerRemove for acct1 from identified adult removes ONLY acct1's records everywhere.
        await core.on_speaker_message(dev, conn, m.SpeakerRemove(account=acct1))
        assert sent[-1] == m.SpeakerRemoved(account=acct1, removed=True, reason="removed")

        # Memories: acct1 cleared from LogMemory AND window; acct2 and alex STAY.
        assert core._log_memory.profile(Viewer(acct1, local=True)) == ""
        assert "piano lesson" in core._log_memory.profile(Viewer(acct2, local=True))
        assert "alex dentist" in core._log_memory.profile(Viewer("alex", local=True))
        win_texts = {e.text for e in core._memory_policy._window}
        assert "temp window note for robin1" not in win_texts
        assert "temp window note for robin2" in win_texts

        # Marked moments: acct1 gone; acct2 and alex STAY.
        assert core._marked_moments.find_matching({acct1}, "robin") == []
        assert core._marked_moments.count_today(acct1) == 0
        assert core._marked_moments.count_today(acct2) == 1
        assert core._marked_moments.count_today("alex") == 1

        # Alarms and reminders: acct1 gone; acct2 and alex STAY.
        assert core._sched.list_entries("kitchen-sat", kind="alarm", owner=acct1) == []
        assert core._sched.list_entries("kitchen-sat", kind="reminder", owner=acct1) == []
        assert len(core._sched.list_entries("kitchen-sat", kind="alarm", owner=acct2)) == 1
        assert len(core._sched.list_entries("kitchen-sat", kind="alarm", owner="alex")) == 1

        # Other open connection: acct1's slot, identity, delivery/own account, and history are gone; k-alex history stays.
        assert robin_state.gateway is not None and not robin_state.gateway.has_slot(acct1)
        assert acct1 not in robin_state.identities
        assert hk1 not in robin_state.histories
        assert hka in robin_state.histories
        assert robin_state.delivery_account is None and robin_state.own_account is None

        # Wire round-trip for the new messages.
        assert m.parse_client(m.encode(m.SpeakerRemove(acct1))) == m.SpeakerRemove(acct1)
        assert m.parse_server(m.encode(m.SpeakerRemoved(acct1, True, "removed"))) == m.SpeakerRemoved(acct1, True, "removed")

        # Even when voice_newcomers_can_manage is True, an unattributed voice-introduced account stays restricted
        # ("unknown") on the core and cannot remove another newcomer by account name alone.
        raw_allow = {**raw, "state_dir": str(tmp_path / "state-allow"), "gateway": {"allow_voice_newcomers": True, "voice_newcomers_can_manage": True}}
        core_allow = HouseholdBrain(parse_config(raw_allow))
        sent_allow: list[Any] = []

        class _ConnAllow:
            room = "kitchen"

            async def send_msg(self, msg: Any) -> None:
                sent_allow.append(msg)

            async def error(self, code: str, message: str, *, turn_id: str | None = None) -> None:
                sent_allow.append(("error", code, message, turn_id))

        ca = _ConnAllow()
        await core_allow.on_speaker_message(dev, ca, m.SpeakerIdentify(account=acct2, method="voice", score=0.9))
        await core_allow.on_speaker_message(dev, ca, m.SpeakerRemove(account=acct1))
        assert sent_allow[-1] == m.SpeakerRemoved(account=acct1, removed=False, reason="refused")

        # Zones / unsupported store reports removed=False, unsupported_store and leaves slot intact.
        core._zone_registry = object()  # type: ignore[assignment]
        await core.on_speaker_message(dev, conn, m.SpeakerRemove(account=acct2))
        assert sent[-1] == m.SpeakerRemoved(account=acct2, removed=False, reason="unsupported_store")
        conn_other_state = core._conn_state(dev, conn_other)
        assert conn_other_state.gateway is not None and conn_other_state.gateway.has_slot(acct2)
        core._zone_registry = None

        await core.shutdown()
        await core_allow.shutdown()

    asyncio.run(run())


def test_p1_3_teen_requires_introducer_confirm_default_and_asked(tmp_path: Path) -> None:
    # Default kind = teen: TV alone cannot become a saved person.
    rig = _Rig(tmp_path / "default_teen", default_kind=Role.TEEN)

    async def run() -> None:
        replies = await rig.enroll_new("Robin", TV, confirm=False)
        assert "about to remember this voice as Robin" in replies[-1]
        assert "Alex, was that Robin speaking?" in replies[-1]
        assert "robin" not in ProfileStore.load(rig.profiles).roles

        # TV tries to confirm twice -> nothing saved.
        assert "need Alex" in await rig.say(TV, YES_CONF)
        end = await rig.say(TV, YES_CONF)
        assert "saved nothing" in end
        assert "robin" not in ProfileStore.load(rig.profiles).roles

        # Introducer confirming saves as teen.
        replies_ok = await rig.enroll_new("Robin", ROBIN, confirm=True)
        assert "I know your voice now" in replies_ok[-1]
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.TEEN

        # ask_kind = True answered "a teen" also requires introducer confirmation before saving.
        rig_ask = _Rig(tmp_path / "ask_teen", ask_kind=True)
        replies_ask = await rig_ask.enroll_new("Robin", TV, confirm=False, kind_answer="A teen.")
        assert "about to remember this voice as Robin" in replies_ask[-1]
        assert "robin" not in ProfileStore.load(rig_ask.profiles).roles
        assert "I know your voice now" in await rig_ask.say(ALEX, YES_CONF)
        assert ProfileStore.load(rig_ask.profiles).roles["robin"] is Role.TEEN

    asyncio.run(run())


@pytest.mark.parametrize("name", ["José", "Jörg", "Zoë", "Émile", "Anne-Marie"])
def test_p2_4_accented_names_refused_before_greeting(tmp_path: Path, name: str) -> None:
    rig = _Rig(tmp_path)

    async def run() -> None:
        reply = await rig.say(ALEX, f"Meet {name}.")
        assert "Hi " not in reply
        assert "from the core" not in reply
        assert "A to Z" in reply
        assert rig.device._meeting is None

    asyncio.run(run())


def test_p2_4_core_checked_before_greeting_and_before_saving(tmp_path: Path) -> None:
    brain = _Brain(refuse_names={"robin"})
    rig = _Rig(tmp_path, brain=brain)

    async def run() -> None:
        # Refused immediately before greeting when core knows Robin.
        reply = await rig.say(ALEX, "Meet Robin.")
        assert "Hi Robin" not in reply
        assert "treating Robin" not in reply
        assert "core can't use that name" in reply
        assert rig.device._meeting is None
        assert brain.checked_names == ["robin"]

        # Unreachable core refuses before greeting too.
        brain.check_status = "core_down"
        down_reply = await rig.say(ALEX, "Meet Sam.")
        assert "Hi Sam" not in down_reply
        assert "can't check with the core" in down_reply
        assert rig.device._meeting is None

        # Core allows at greeting, then refuses before saving -> never claims "treating Pat as...".
        brain.check_status = None
        await rig.say(ALEX, "Meet Pat.")
        await rig.say(PAT, YES)
        brain.refuse_names.add("pat")
        final = ""
        for _ in range(4):
            final = await rig.say(PAT, WORDS, 8.0)
            if "didn't save" in final or "I know your voice" in final:
                break
        assert "didn't save Pat's voice" in final
        assert "treating Pat" not in final
        assert "pat" not in ProfileStore.load(rig.profiles).roles

    asyncio.run(run())


@pytest.mark.parametrize("phrase", [
    "Meet friends",
    "Meet Friends.",
    "Can you meet deadlines?",
    "can you meet deadlines",
    "Meet Friday",
    "Meet Dinner",
    "Meet requirements.",
    "Meet up.",
    "Meet tomorrow.",
    "Meet me.",
    "I'm late. Meet Robin.",
    "Can you meet Robin?",
    "Meet Robin for dinner.",
])
def test_p2_5_everyday_phrases_stay_ordinary_talk(tmp_path: Path, phrase: str) -> None:
    rig = _Rig(tmp_path, newcomers={"sam": "k-sam"})

    async def run() -> None:
        assert await rig.say(ALEX, phrase) == "from the core"
        assert rig.device._meeting is None

    asyncio.run(run())


def test_p2_5_configured_newcomer_sentences_still_work(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, newcomers={"sam": "k-sam"})

    async def run() -> None:
        for sentence in ("I'm late. Meet Sam.", "Can you get to know Sam?", "Hi, meet Sam. She's my daughter."):
            reply = await rig.say(ALEX, sentence)
            assert "Hi Sam" in reply
            await rig.say(ALEX, "stop.")

    asyncio.run(run())


def test_p2_6_voice_introduced_person_cannot_manage_until_allowed(tmp_path: Path) -> None:
    # Default config is strict (False), and admin classes marks it MORE/told/default=False.
    assert GatewayConfig().voice_newcomers_can_manage is False
    kind = HOUSEHOLD["gateway.voice_newcomers_can_manage"]
    assert kind.means is Means.MORE and kind.default is False and kind.told is True

    rig = _Rig(tmp_path)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        await rig.enroll_new("Sam", SAM, introducer=ALEX)
        assert "treating Sam as a child now" in await rig.say(ALEX, "Change Sam to a child.")

        # Default (disallowed): Robin cannot introduce, change kind, or forget.
        r_meet = await rig.say(ROBIN, "Meet Pat.")
        assert "admin page" in r_meet and rig.device._meeting is None
        r_change = await rig.say(ROBIN, "Change Sam to an adult.")
        assert "admin page" in r_change
        assert ProfileStore.load(rig.profiles).roles["sam"] is Role.CHILD
        r_forget = await rig.say(ROBIN, "Forget Sam.")
        assert "admin page" in r_forget
        assert "sam" in ProfileStore.load(rig.profiles).roles

        # Robin also cannot decline or confirm Pat during Alex's introduction (goes straight through _adult()).
        await rig.say(ALEX, "Meet Pat.")
        await rig.say(PAT, YES)
        for _ in range(4):
            r = await rig.say(PAT, WORDS, 8.0)
            if "about to remember" in r:
                break
        assert "need Alex" in await rig.say(ROBIN, "No.")
        assert rig.device._meeting is not None
        end = await rig.say(ROBIN, "Yes, that was Pat.")
        assert "saved nothing" in end
        assert "pat" not in ProfileStore.load(rig.profiles).roles

        # Once allowed by household setting, Robin can introduce, change kind, and forget.
        rig.brain.voice_newcomers_can_manage = True
        assert "Hi Pat" in await rig.say(ROBIN, "Meet Pat.")
        await rig.say(ROBIN, "stop.")
        assert "needs confirmation" in await rig.say(ROBIN, "Change Sam to an adult.")
        assert "treating Sam as an adult now" in await rig.say(ROBIN, "Yes, change Sam to an adult.")
        assert ProfileStore.load(rig.profiles).roles["sam"] is Role.ADULT
        assert "deletes what I learned" in await rig.say(ROBIN, "Forget Sam.")
        assert "no longer know Sam" in await rig.say(ROBIN, "Yes, delete Sam's voice.")
        assert "sam" not in ProfileStore.load(rig.profiles).roles

    asyncio.run(run())


def test_surviving_mutants_covered(tmp_path: Path) -> None:
    rig = _Rig(
        tmp_path,
        change_kind_s=30.0,
        max_new_per_day=1,
        extra_accounts={"maya": "k-maya"},
        extra_enroll={"maya": (Role.ADULT, MAYA)},
    )

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)

        # Mutant 1: the 30s window is ONLY for the introducer (Maya cannot use it even for "change that").
        m1 = await rig.say(MAYA, "Change that to a child.")
        assert "needs confirmation" in m1
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT
        await rig.say(MAYA, "No.")

        # Mutant 5: people from settings (Maya) cannot be changed by voice (must not open confirmation).
        m5 = await rig.say(ALEX, "Change Maya to a child.")
        assert "admin page" in m5 and "needs confirmation" not in m5
        assert rig.device._changing_kind is None
        assert ProfileStore.load(rig.profiles).roles["maya"] is Role.ADULT

        # Move past 30s window.
        rig.now += 31.0

        # Mutant 4: no change to one's own kind even AFTER the 30s window.
        m4 = await rig.say(ROBIN, "Change Robin to a child.")
        assert "can't change your own" in m4
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT

        # Mutant 2: confirmation ONLY by the one who asked (Alex asks, Maya says yes -> refused).
        ask = await rig.say(ALEX, "Change Robin to a child.")
        assert "needs confirmation" in ask
        m2 = await rig.say(MAYA, "Yes, change Robin to a child.")
        assert "need Alex" in m2
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT

        # Mutant 3: confirmation ONLY from a clear voice (session voice -> refused).
        orig_certain = rig.device._voices.certain
        try:
            await rig.device.pick(_pcm(ALEX), "Yes, change Robin to a child.")
            rig.device._voices.certain = False
            m3 = await rig.device.reply("Yes, change Robin to a child.", [], _Access("k-alex"))
        finally:
            rig.device._voices.certain = orig_certain
        assert "need Alex" in m3
        assert ProfileStore.load(rig.profiles).roles["robin"] is Role.ADULT

        # Cancel pending confirmation.
        await rig.say(ALEX, "No.")

        # Mutant 10: forgetting ends the 30s window.
        rig.now = 100.0
        rig_forget = _Rig(tmp_path / "m10", change_kind_s=30.0)
        await rig_forget.enroll_new("Robin", ROBIN)
        assert "deletes what I learned" in await rig_forget.say(ALEX, "Forget Robin.")
        assert "no longer know Robin" in await rig_forget.say(ALEX, "Yes, delete Robin's voice.")
        assert await rig_forget.say(ALEX, "Change that to a child.") == "from the core"

        # Mutant 6: daily limit checked again when saving (another process adds one before save).
        rig_lim = _Rig(tmp_path / "m6", max_new_per_day=1)
        await rig_lim.say(ALEX, "Meet Pat.")
        await rig_lim.say(PAT, YES)
        store = ProfileStore.load(rig_lim.profiles)
        store.enroll("sam", Role.ADULT, [_embed(np.full(16000, int(SAM * 3000), "<i2") / 32768)])
        store.mark_introduced("sam", by="alex", day=rig_lim.day, at=1798750000.0)
        store.save(rig_lim.profiles)
        end = ""
        for _ in range(4):
            end = await rig_lim.say(PAT, WORDS, 8.0)
            if "about to remember" in end or "stopped" in end or "I know your voice" in end:
                break
        if "about to remember" in end:
            end = await rig_lim.say(ALEX, "Yes, that was Pat.")
        assert "saved nothing" in end
        assert "pat" not in ProfileStore.load(rig_lim.profiles).roles

        # Mutant 9: an introduced entry whose account equals a configured account is ignored by SavedVoices.
        rig_m9 = _Rig(tmp_path / "m9")
        store9 = ProfileStore.load(rig_m9.profiles)
        store9.enroll("sneaky", Role.ADULT, [_embed(np.full(16000, int(ROBIN * 3000), "<i2") / 32768)])
        store9.introduced["sneaky"] = _IntroducedVoice(account="k-alex", day=rig_m9.day, by="alex", at=1.0)
        store9.save(rig_m9.profiles)
        saved9 = SavedVoices(
            rig_m9.profiles, {"alex": "k-alex"}, "k-someone",
            lambda s, a: VoicePicker(_embed, s, a, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        )
        assert await saved9.pick(_pcm(ROBIN)) == "k-someone"

    asyncio.run(run())


def test_mutants_7_and_8_core_reserved_names_and_account_key_collision(tmp_path: Path) -> None:
    # Mutant 7: HouseholdBrain._new_conn_state tells GatewayRegistry which names are taken.
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "devices": [
            {
                "device_id": "kitchen",
                "token_sha256": "a" * 64,
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {"k-alex": {"person": "Alex", "ceiling": "adult"}},
            },
            {
                "device_id": "bedroom",
                "token_sha256": "b" * 64,
                "user": "Maya",
                "ceiling": "adult",
            },
        ],
    }
    core = HouseholdBrain(parse_config(raw))
    dev = Device(device_id="kitchen", gateway=True)
    gw = core._new_conn_state(dev).gateway
    assert gw is not None
    for taken in ("voice-alex-11111111", "voice-maya-11111111", "voice-kitchen-11111111", "voice-bedroom-11111111"):
        ev = gw.identify(taken, score=0.9, method="voice")
        assert ev is not None and ev.reason == "identify_refused", taken
    assert gw.identify("voice-robin-11111111", score=0.9, method="voice").state == "identified"  # type: ignore[union-attr]

    # Mutant 8: a name matching an attested account KEY OR person (without reserved_people) is refused.
    reg = GatewayRegistry(
        {"dana": AttestedAccount(person="Patty", ceiling="adult")},
        GatewayConfig(allow_voice_newcomers=True),
    )
    assert reg.identify("voice-dana-11111111", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]
    assert reg.identify("voice-patty-11111111", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]


def test_round3_server_announces_manage_setting_and_blocks_non_gateway_remove(tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace

    from onmysayso_client.core_brain import CoreBrain
    from onmysayso_client.settings import CoreConfig
    from web_client.devices import digest
    from web_client.server import Connection, RefusedLogins

    class _FakeWs:
        closed = False

        def __init__(self, incoming: list[str] | None = None) -> None:
            self.sent: list[dict[str, Any]] = []
            self._incoming = list(incoming or ())

        async def send_str(self, data: str) -> None:
            self.sent.append(json.loads(data))

        async def send_bytes(self, data: bytes) -> None:
            pass

        async def receive(self) -> dict[str, Any]:
            return {"type": "websocket.receive", "text": self._incoming.pop(0)} if self._incoming else {"type": "websocket.disconnect"}

        async def send(self, msg: dict[str, Any]) -> None:
            if "text" in msg:
                self.sent.append(json.loads(msg["text"]))

        async def close(self, code: int = 1000, message: bytes = b"") -> None:
            self.closed = True

    class _FakeClientWs:
        closed = False
        _response = SimpleNamespace(
            history=(),
            connection=SimpleNamespace(
                transport=SimpleNamespace(get_extra_info=lambda k: ("127.0.0.1", 1234) if k == "peername" else None)
            ),
        )

        def __init__(self, hello_ok: dict[str, Any]) -> None:
            self._hello_ok = hello_ok
            self._msgs = [
                json.dumps(hello_ok),
                json.dumps({"type": "speaker.state", "account": "k-alex", "state": "identified", "reason": "identified"}),
            ]

        async def send_str(self, data: str) -> None:
            pass

        async def receive_str(self) -> str:
            return self._msgs.pop(0)

        async def receive(self, **_k: Any) -> Any:
            if self._msgs:
                return SimpleNamespace(type=1, data=self._msgs.pop(0))  # WSMsgType.TEXT == 1
            await asyncio.sleep(3600)

        def __aiter__(self) -> Any:
            return self

        async def __anext__(self) -> Any:
            if self._msgs:
                return SimpleNamespace(type=1, data=self._msgs.pop(0))
            raise StopAsyncIteration

        async def close(self) -> None:
            self.closed = True

    class _FakeSession:
        def __init__(self, hello_ok: dict[str, Any]) -> None:
            self._hello_ok = hello_ok

        async def ws_connect(self, *_a: Any, **_k: Any) -> _FakeClientWs:
            return _FakeClientWs(self._hello_ok)

        async def close(self) -> None:
            pass

    token = "t" * 32
    dev = Device(device_id="sat", token_sha256=digest(token), gateway=True)
    devices = {"sat": dev}

    async def run() -> None:
        for flag in (False, True):
            hello_raw = json.dumps({
                "type": "hello", "protocol": 1, "device_id": "sat", "token": token,
                "client_kind": "satellite", "capabilities": {"audio_out": []}, "room": "kitchen",
            })
            ws = _FakeWs([hello_raw])
            brain = SimpleNamespace(
                saves_requests=False,
                announce_ha_only=False,
                voice_newcomers_can_manage=flag,
                voice_newcomer_default_kind="adult",
                router_features=(),
                smoke_router_feature=lambda: None,
                on_speaker_message=lambda *_a, **_k: None,
            )
            cfg = SimpleNamespace(
                brain=brain,
                limits={"max_text_chars": 1000, "max_text_frame_bytes": 4096, "max_audio_frame_bytes": 4096, "max_turn_audio_s": 30, "max_control_per_s": 100, "max_audio_bytes_per_s": 100_000},
                version=None,
                hello_timeout_s=5.0,
                devices=devices,
                clock=lambda: 1.0,
            )
            conn = Connection(cfg, ws.receive, ws.send, peer="127.0.0.1", encrypted=True, has_origin=False, refused=RefusedLogins(cfg.clock, devices))  # type: ignore[arg-type]
            await conn.handshake()
            hello_ok = ws.sent[-1]
            assert ("voice_newcomers_adult_manage" in hello_ok["features"]) is flag
            assert ("voice_newcomers_adult" in hello_ok["features"]) is not flag

            # Real CoreBrain client parses hello.ok.features and mirrors the flag onto CoreBrain.
            cb = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "sat", "T"), token, room="kitchen")
            client = cb._client_for("k-alex")
            client._get_session = lambda ho=hello_ok: _FakeSession(ho)  # type: ignore[assignment]
            await client.ensure_connected()
            assert client.voice_newcomers_can_manage is flag
            assert cb.voice_newcomers_can_manage is flag
            await client.close()

        # Non-gateway Connection.on_text refuses speaker.remove with bad_message.
        ws_plain = _FakeWs()
        called: list[Any] = []

        async def record_speaker(*args: Any) -> None:
            called.append(args)

        cfg_plain = SimpleNamespace(
            brain=SimpleNamespace(on_speaker_message=record_speaker),
            limits={"max_text_chars": 1000, "max_text_frame_bytes": 4096, "max_audio_frame_bytes": 4096, "max_turn_audio_s": 30, "max_control_per_s": 100, "max_audio_bytes_per_s": 100_000},
            version=None,
            devices={"plain": Device(device_id="plain", gateway=False)},
            clock=lambda: 1.0,
        )
        conn_plain = Connection(cfg_plain, ws_plain.receive, ws_plain.send, peer="127.0.0.1", encrypted=True, has_origin=False, refused=RefusedLogins(cfg_plain.clock, cfg_plain.devices))  # type: ignore[arg-type]
        conn_plain.device = cfg_plain.devices["plain"]
        await conn_plain.on_text(m.encode(m.SpeakerRemove(account="voice-robin-11111111")))
        assert called == []
        assert ws_plain.sent[-1]["type"] == "error" and ws_plain.sent[-1]["code"] == "bad_message"

        # CoreBrain.forget_voice_account never falls back to another person's open connection.
        cb = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T"), "tok")
        child_sent: list[str] = []

        class _OpenChild:
            _ws = _FakeWs()

            async def forget_voice_account(self, account: str, *, timeout_s: float) -> tuple[bool, str]:
                child_sent.append(account)
                return True, "removed"

        cb._clients["k-child"] = _OpenChild()  # type: ignore[assignment]
        assert await cb.forget_voice_account("voice-robin-11111111", by=None) == (False, "refused")
        assert child_sent == []

        async def fail_connect(identity: str) -> str:
            return "not_identified"

        cb.ensure_connected = fail_connect  # type: ignore[method-assign]
        assert await cb.forget_voice_account("voice-robin-11111111", by="k-alex") == (False, "refused")
        assert child_sent == []

    asyncio.run(run())


def test_round3_memory_policy_close_joins_worker_thread(tmp_path: Path) -> None:
    from onmysayso_memory.memory import LogMemory, MemoryPolicy

    policy = MemoryPolicy(LogMemory(tmp_path / "mem.sqlite"))
    assert policy._worker.is_alive()
    policy.close()
    assert not policy._worker.is_alive()


# ================================================================================================
# Round 4 regression tests (pending clear with zones, P1/P2 mutant gaps)
# ================================================================================================


def test_round4_zones_store_returns_unsupported_and_deletes_print(tmp_path: Path) -> None:
    """Real core with [memory] zones returns unsupported_store; print is deleted at once and admin shows the account."""
    from onmysayso_voice.speakerid.policy import load_pending_clear

    people_p = tmp_path / "people.toml"
    people_p.write_text(
        '[people.alex]\nprofile = "adult"\nmatrix = ["k-alex"]\ndevices = []\n'
        '[privacy]\nstore_guests = false\nstore_children = true\n',
        encoding="utf-8",
    )
    zones_p = tmp_path / "zones.toml"
    zones_p.write_text(
        'default_zone = "home"\n\n'
        '[zones.home]\nengine = "log"\nreaders = ["alex"]\ncross_zone_read = []\nallow_person_private = true\n'
        f'[zones.home.location]\nkind = "local"\npath = "{tmp_path / "home.sqlite"}"\n',
        encoding="utf-8",
    )
    household = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "gateway": {"allow_voice_newcomers": True},
        "memory": {"zones_path": str(zones_p), "people_path": str(people_p)},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                "k-alex": {"person": "Alex", "ceiling": "adult"},
            },
        }],
    }
    cfg = parse_config(household)
    core = HouseholdBrain(cfg)
    dev = Device(device_id="kitchen-sat", gateway=True)
    sent: list[Any] = []

    class _Conn:
        room = "kitchen"

        async def send_msg(self, msg: Any) -> None:
            sent.append(msg)

        async def error(self, code: str, message: str, *, turn_id: str | None = None) -> None:
            sent.append(("error", code, message, turn_id))

    class _CoreAdapterBrain:
        voice_newcomers_can_manage = False

        async def reply(self, text: str, history: list[dict[str, str]], access: Any, **kwargs: Any) -> str:
            return "ok"

        async def forget_voice_account(self, account: str, *, by: str | None = None) -> tuple[bool, str]:
            conn = _Conn()
            await core.on_speaker_message(dev, conn, m.SpeakerIdentify(account=by or "", method="voice", score=0.9))
            await core.on_speaker_message(dev, conn, m.SpeakerRemove(account=account))
            res = sent[-1]
            assert isinstance(res, m.SpeakerRemoved)
            return res.removed, res.reason

    rig = _Rig(tmp_path / "sat", brain=_CoreAdapterBrain())

    async def run() -> None:
        try:
            await rig.enroll_new("Robin", ROBIN)
            acct = ProfileStore.load(rig.profiles).introduced["robin"].account
            assert "deletes what I learned" in await rig.say(ALEX, "Forget Robin.")
            reply = await rig.say(ALEX, "Yes, delete Robin's voice.")
            assert "no longer know Robin" in reply
            assert "memory store cannot clear" in reply
            assert "Remove it on the core first" not in reply
            assert "robin" not in ProfileStore.load(rig.profiles).roles
            assert load_pending_clear(rig.profiles) == {acct: "unsupported_store"}

            # Admin page surfaces the account with the unsupported_store explanation.
            sat_toml = (
                f'[device]\nhost = "127.0.0.1"\n'
                f'[room]\nname = "kitchen"\nkind = "shared"\naccount = "k-someone"\n'
                f'[core]\nurl = "ws://127.0.0.1:8765"\ndevice_id = "kitchen-sat"\ntoken_env = "T"\n'
                f'[stt]\nhost = "127.0.0.1"\nport = 10300\n'
                f'[tts]\nhost = "127.0.0.1"\nport = 10200\n'
                f'[people]\nprofiles = "{rig.profiles}"\nunknown = "k-someone"\naccounts = {{ alex = "k-alex" }}\n'
            )
            draft = Draft(household=household, satellites={"kitchen-sat": sat_toml}, labels={"satellites": {"kitchen-sat": {"name": "Kitchen"}}})

            class _Ws:
                def current(self) -> Any:
                    return type("Snap", (), {"draft": draft, "cfg": cfg})()

                def config(self) -> Any:
                    return cfg

            ws = _Ws()
            live = RealLive(ws, core=("127.0.0.1", 8765))  # type: ignore[arg-type]
            listing = people_list(type("Ctx", (), {"ws": ws, "live": live})(), {})  # type: ignore[arg-type]
            assert len(listing["pending_clear"]) == 1
            assert listing["pending_clear"][0]["account"] == acct
            assert listing["pending_clear"][0]["reason"] == "unsupported_store"
            assert "cannot clear" in listing["pending_clear"][0]["says"].lower()
        finally:
            await core.shutdown()

    asyncio.run(run())


def test_round4_memory_stored_under_account_not_name(tmp_path: Path) -> None:
    """Real turn for a voice-introduced account stores memories under the unique account id, never the plain name."""
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "gateway": {"allow_voice_newcomers": True},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {"k-alex": {"person": "Alex", "ceiling": "adult"}},
        }],
    }
    cfg = parse_config(raw)

    class _RememberLLM:
        def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
            if any(msg.get("role") == "tool" for msg in messages):
                yield ("text", "I will remember that.")
                return
            yield ("calls", [{"id": "c1", "name": "remember", "args": {"fact": "prefers green tea"}}])

    core = HouseholdBrain(cfg)
    core._local_llm = _RememberLLM()  # type: ignore[assignment]
    core._hosted_llm = None
    dev = Device(device_id="kitchen-sat", gateway=True)
    acct = "voice-robin-11111111"

    class _Conn:
        room = "kitchen"
        in_house = True
        satellite_kind = "room_speaker"
        smoke = False
        busy = False

        def __init__(self) -> None:
            self.caps: dict[str, Any] = {}

        async def send_msg(self, msg: Any) -> None:
            pass

        async def error(self, code: str, message: str, *, turn_id: str | None = None) -> None:
            pass

    conn = _Conn()

    async def run() -> None:
        try:
            await core.on_connect(dev, conn)
            await core.on_speaker_message(dev, conn, m.SpeakerIdentify(account=acct, method="voice", score=0.9))
            # Unattributed voice-newcomer account stays restricted and cannot write memory.
            st = core._conn_state(dev, conn)
            assert st.gateway is not None and st.gateway.view_for(acct).ceiling == "unknown"
            # When a slot is attributed as adult (simulated directly, never via name-alone identify),
            # memories are stored under the unique account id, never the plain name.
            from household.gateway import SpeakerSlot

            slot = SpeakerSlot(acct, person="robin", ceiling="adult", caps=PROFILES["adult"] & ~HIGH_HARM)
            slot.identify(score=0.9, method="voice")
            st.gateway._slots[acct] = slot
            sp = m.TurnSpeaker(account=acct, voice=m.SpeakerVoice(how="voice", alike=True))
            await core.on_turn_start(dev, conn, "t1", sp)
            out = [chunk async for chunk in core.reply(
                conn=conn,
                device=dev,
                turn_id="t1",
                text="Please remember I prefer green tea.",
                mode="normal",
                guest=False,
                child=False,
                speaker=sp,
                turn_source="wake",
                playing=False,
            )]
            assert "remember" in "".join(out).lower()
            assert core._memory_policy is not None and core._log_memory is not None
            core._memory_policy.flush()
            assert "green tea" in core._log_memory.profile(Viewer(acct, local=True))
            assert "green tea" not in core._log_memory.profile(Viewer("robin", local=True))
            assert "green tea" not in core._log_memory.profile(Viewer("Robin", local=True))
        finally:
            await core.shutdown()

    asyncio.run(run())


def test_round4_ceiling_picker_ignores_introduced_claiming_configured_account(tmp_path: Path) -> None:
    """CeilingPicker ignores an introduced voice whose stored account matches a configured or unknown account."""
    profiles = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [_embed(np.full(16000, ALEX * 3000 / 32768, np.float32))])
    store.enroll("robin", Role.CHILD, [_embed(np.full(16000, ROBIN * 3000 / 32768, np.float32))])
    store.mark_introduced("robin", by="alex", day="2026-12-31", at=1.0, account="k-alex")
    store.save(profiles)

    people = People(profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
    saved = SavedVoices(
        profiles, {"alex": "k-alex"}, "k-someone",
        lambda s, a: VoicePicker(_embed, s, a, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
    )
    cp = CeilingPicker(
        saved, people, private=False, unknown_ceiling=Tier.RESTRICTED,
        turn_source=lambda: TurnSource.WAKE,
    )

    async def run() -> None:
        # Robin's forged introduced entry claiming configured adult account k-alex must be ignored by CeilingPicker.
        assert await cp.pick(_pcm(ALEX)) == "k-alex"
        assert "robin" not in cp._introduced
        assert cp.ceiling is Tier.ADULT
        # And when Robin speaks, SavedVoices also refuses to map Robin to k-alex.
        picked = await cp.pick(_pcm(ROBIN))
        assert picked == "k-someone"
        assert cp.ceiling is Tier.RESTRICTED

    asyncio.run(run())


def test_round4_marked_moment_saved_under_account_not_name(tmp_path: Path) -> None:
    """Real turn and mark turn save both RecentTurn and marked moment file under the unique account id, not plain name."""
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "gateway": {"allow_voice_newcomers": True},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {"k-alex": {"person": "Alex", "ceiling": "adult"}},
        }],
    }
    cfg = parse_config(raw)

    class _PlainLLM:
        def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
            yield ("text", "Here is an answer.")

    core = HouseholdBrain(cfg)
    core._local_llm = _PlainLLM()  # type: ignore[assignment]
    core._hosted_llm = None
    dev = Device(device_id="kitchen-sat", gateway=True)
    acct = "voice-robin-11111111"
    sent: list[Any] = []

    class _Conn:
        room = "kitchen"
        in_house = True
        satellite_kind = "room_speaker"
        smoke = False
        busy = False

        def __init__(self) -> None:
            self.caps: dict[str, Any] = {}

        async def send_msg(self, msg: Any) -> None:
            sent.append(msg)

        async def error(self, code: str, message: str, *, turn_id: str | None = None) -> None:
            sent.append(("error", code, message, turn_id))

    conn = _Conn()
    sp = m.TurnSpeaker(account=acct, voice=m.SpeakerVoice(how="voice", alike=True))

    async def run() -> None:
        try:
            await core.on_connect(dev, conn)
            await core.on_speaker_message(dev, conn, m.SpeakerIdentify(account=acct, method="voice", score=0.9))
            st = core._conn_state(dev, conn)
            assert st.gateway is not None and st.gateway.view_for(acct).ceiling == "unknown"
            from household.gateway import SpeakerSlot

            slot = SpeakerSlot(acct, person="robin", ceiling="adult", caps=PROFILES["adult"] & ~HIGH_HARM)
            slot.identify(score=0.9, method="voice")
            st.gateway._slots[acct] = slot
            await core.on_turn_start(dev, conn, "t1", sp)
            async for _ in core.reply(conn=conn, device=dev, turn_id="t1", text="What is the weather?", mode="normal", guest=False, child=False, speaker=sp, turn_source="wake", playing=False):
                pass
            await core.on_turn_start(dev, conn, "t2", sp)
            async for _ in core.reply(conn=conn, device=dev, turn_id="t2", text="that was wrong", mode="normal", guest=False, child=False, speaker=sp, turn_source="wake", playing=False):
                pass

            moments_dir = tmp_path / "state" / "marked-moments"
            files = sorted(moments_dir.glob("*.json"))
            assert len(files) == 1
            saved_moment = json.loads(files[0].read_text(encoding="utf-8"))
            assert saved_moment["person"] == acct
            assert saved_moment["person"].lower() != "robin"
            assert core._marked_moments.count_today(acct) == 1
            assert core._marked_moments.count_today("robin") == 0
            assert core._marked_moments.count_today("Robin") == 0

            # SpeakerRemove from an identified adult clears the marked moment stored under acct.
            alex_conn = _Conn()
            await core.on_speaker_message(dev, alex_conn, m.SpeakerIdentify(account="k-alex", method="voice", score=0.9))
            await core.on_speaker_message(dev, alex_conn, m.SpeakerRemove(account=acct))
            assert sent[-1] == m.SpeakerRemoved(account=acct, removed=True, reason="removed")
            assert list(moments_dir.glob("*.json")) == []
        finally:
            await core.shutdown()

    asyncio.run(run())


def test_round4_smoke_connection_refused_even_when_state_populated(tmp_path: Path) -> None:
    """The state.smoke check itself refuses speaker.remove even if delivery_account and sure_who were somehow populated."""
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "gateway": {"allow_voice_newcomers": True},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {"k-alex": {"person": "Alex", "ceiling": "adult"}},
        }],
    }
    cfg = parse_config(raw)
    core = HouseholdBrain(cfg)
    dev = Device(device_id="kitchen-sat", gateway=True)
    acct = "voice-robin-11111111"
    sent: list[Any] = []

    class _Conn:
        room = "kitchen"

        async def send_msg(self, msg: Any) -> None:
            sent.append(msg)

        async def error(self, code: str, message: str, *, turn_id: str | None = None) -> None:
            sent.append(("error", code, message, turn_id))

    async def run() -> None:
        try:
            assert core._memory_policy is not None and core._log_memory is not None
            core._memory_policy.append(Event(session_id="s1", said_by=acct, kind="remember", text="keep this note"))
            core._memory_policy.flush()

            smoke_conn = _Conn()
            await core.on_speaker_message(dev, smoke_conn, m.SpeakerIdentify(account="k-alex", method="voice", score=0.9))
            smoke_state = core._conn_state(dev, smoke_conn)
            smoke_state.smoke = True
            # Populate delivery_account and sure_who so only the state.smoke guard stops removal.
            assert smoke_state.delivery_account == "k-alex" and smoke_state.sure_who is True

            await core.on_speaker_message(dev, smoke_conn, m.SpeakerRemove(account=acct))
            assert sent[-1] == m.SpeakerRemoved(account=acct, removed=False, reason="refused")
            assert "keep this note" in core._log_memory.profile(Viewer(acct, local=True))
        finally:
            await core.shutdown()

    asyncio.run(run())



class _CannotClear(_Brain):
    """A core that answers that its store cannot clear, and notes what it was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    async def forget_voice_account(self, account: str, *, by: str | None = None) -> tuple[bool, str]:
        self.asked.append(account)
        return False, "unsupported_store"


def test_the_print_goes_even_when_the_account_cannot_be_noted(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, brain=_CannotClear())

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        (tmp_path / "voices.npz.to-clear.json").mkdir()  # the note cannot be written
        await rig.say(ALEX, "Forget Robin.")
        reply = await rig.say(ALEX, "Yes, delete Robin's voice.")
        assert "no longer know Robin" in reply and "couldn't write that down" in reply
        assert "account name is kept" not in reply
        assert "robin" not in ProfileStore.load(rig.profiles).roles

    assert rig.profiles == tmp_path / "voices.npz"
    asyncio.run(run())


def test_a_retry_never_clears_somebody_whose_voice_is_still_saved(tmp_path: Path) -> None:
    from onmysayso_voice.speakerid.policy import record_pending_clear

    brain = _CannotClear()
    rig = _Rig(tmp_path, brain=brain)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN)
        acct = ProfileStore.load(rig.profiles).introduced["robin"].account
        assert record_pending_clear(rig.profiles, acct, "core_down")
        brain.asked.clear()
        await rig.device._retry_pending_clear(asker_account="k-alex")
        assert brain.asked == []

    asyncio.run(run())


def test_an_unreadable_list_is_kept_aside_not_overwritten(tmp_path: Path) -> None:
    from onmysayso_voice.speakerid.policy import load_pending_clear, record_pending_clear

    profiles = tmp_path / "voices.npz"
    (tmp_path / "voices.npz.to-clear.json").write_text('{"voice-robin-0', encoding="utf-8")
    assert record_pending_clear(profiles, "voice-sam-00000000")
    assert load_pending_clear(profiles) == {"voice-sam-00000000": "pending"}
    assert (tmp_path / "voices.npz.to-clear.json.unreadable").read_text(encoding="utf-8") == '{"voice-robin-0'


# ================================================================================================
# Review-meet5 regression tests
# ================================================================================================


def test_review_gateway_refuses_configured_voice_newcomer_namespace(tmp_path: Path) -> None:
    # Config rejects an attested_accounts key in the reserved voice-<name>-<8hex> namespace.
    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "tok", "dry_run": True},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                "voice-robin-a1b2c3d4": {"person": "Alex", "ceiling": "adult", "caps": "all"},
            },
        }],
    }
    with pytest.raises(ValueError, match="reserved voice-newcomer format"):
        parse_config(raw)

    # Even if GatewayRegistry is built directly bypassing parse_config, a colliding configured account is refused.
    reg = GatewayRegistry(
        {"voice-robin-a1b2c3d4": AttestedAccount(person="Alex", ceiling="adult", caps="all")},
        GatewayConfig(allow_voice_newcomers=True, attested_adult_caps="all"),
    )
    ev = reg.identify("voice-robin-a1b2c3d4", score=0.95, method="voice")
    assert ev is not None and ev.reason == "identify_refused"
    assert reg._try_register_voice_newcomer("voice-robin-a1b2c3d4") is None


def test_review_daily_limit_counts_beyond_64_and_canceled_save_reverts(tmp_path: Path) -> None:
    # Daily limit > 64 stays exact even after all profiles are forgotten on the same day.
    store = ProfileStore()
    day = "2026-12-31"
    for i in range(69):
        name = f"person{i}"
        store.enroll(name, Role.ADULT, [_embed(np.full(16000, int(ROBIN * 3000), "<i2") / 32768)])
        store.mark_introduced(name, by="alex", day=day, at=float(i))
        store.forget(name)
    assert store.added_on(day) == 69  # just under limit 70
    store.enroll("person69", Role.ADULT, [_embed(np.full(16000, int(ROBIN * 3000), "<i2") / 32768)])
    store.mark_introduced("person69", by="alex", day=day, at=69.0)
    store.forget("person69")
    assert store.added_on(day) == 70  # at limit 70
    # Survives save/load round-trip.
    path = tmp_path / "voices.npz"
    store.save(path)
    reloaded = ProfileStore.load(path)
    assert reloaded.added_on(day) == 70

    # Canceled save rolls back its daily-limit count, while normal forget keeps it.
    rig = _Rig(tmp_path / "cancel", max_new_per_day=1)

    async def run() -> None:
        from onmysayso_voice.speakerid.introduce import _InFlightLearn
        import threading

        entry = _InFlightLearn(task=None, cancel=threading.Event())
        rig.device._in_flight_learn["robin"] = entry
        clips = [np.full(int(8 * 16000), int(ROBIN * 3000), dtype="<i2").astype(np.float32) / 32768 for _ in range(2)]
        res = rig.device._learn("robin", clips, introduced_by="alex")
        assert res is None
        assert entry.marked_day == rig.day
        assert ProfileStore.load(rig.profiles).added_on(rig.day) == 1
        rig.device._revert_learn("robin", entry)
        assert ProfileStore.load(rig.profiles).added_on(rig.day) == 0
        assert "robin" not in ProfileStore.load(rig.profiles).roles

    asyncio.run(run())


def test_review_concurrent_name_collision_and_stale_role_override(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, max_new_per_day=5)
    clips = [np.full(int(8 * 16000), int(ROBIN * 3000), dtype="<i2").astype(np.float32) / 32768 for _ in range(2)]
    other_clips = [np.full(int(8 * 16000), int(SAM * 3000), dtype="<i2").astype(np.float32) / 32768 for _ in range(2)]

    # Another satellite enrolls "robyn" concurrently (too similar to "robin"); _learn rechecks inside changing().
    ext = ProfileStore.load(rig.profiles)
    ext.enroll("robyn", Role.ADULT, [_embed(other_clips[0])])
    ext.mark_introduced("robyn", by="alex", day=rig.day, at=10.0)
    ext.save(rig.profiles)
    from onmysayso_voice.speakerid.introduce import _NAME_COLLISION

    assert rig.device._learn("robin", clips, introduced_by="alex") == _NAME_COLLISION
    after = ProfileStore.load(rig.profiles)
    assert "robin" not in after.roles
    assert after.added_on(rig.day) == 1  # only "robyn" counted

    # Stale role_override=Role.ADULT during re-enrollment never raises a concurrently changed Role.CHILD back to adult.
    st = ProfileStore.load(rig.profiles)
    st.roles["robyn"] = Role.CHILD
    st.save(rig.profiles)
    assert rig.device._learn("robyn", other_clips, role_override=Role.ADULT) is None
    assert ProfileStore.load(rig.profiles).roles["robyn"] is Role.CHILD


def test_review_configured_newcomer_cannot_change_kind_by_voice(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, newcomers={"pat": "k-pat"})
    st = ProfileStore.load(rig.profiles)
    st.enroll("pat", Role.CHILD, [_embed(np.full(16000, int(PAT * 3000), "<i2") / 32768)])
    st.save(rig.profiles)

    async def run() -> None:
        reply = await rig.say(ALEX, "Change Pat to an adult.")
        assert "admin page" in reply
        assert ProfileStore.load(rig.profiles).roles["pat"] is Role.CHILD
        assert "admin page" in rig.device._apply_kind_change("pat", Role.ADULT)
        assert ProfileStore.load(rig.profiles).roles["pat"] is Role.CHILD

    asyncio.run(run())


def test_review_people_speakers_and_transport_include_introduced_accounts(tmp_path: Path) -> None:
    from onmysayso_client.people import people_speakers

    profiles = tmp_path / "voices.npz"
    st = ProfileStore()
    st.enroll("alex", Role.ADULT, [_embed(np.full(16000, int(ALEX * 3000), "<i2") / 32768)])
    st.enroll("robin", Role.CHILD, [_embed(np.full(16000, int(ROBIN * 3000), "<i2") / 32768)])
    st.mark_introduced("robin", by="alex", day="2026-12-31", at=1.0, account="voice-robin-a1b2c3d4")
    # Colliding introduced entry must be ignored.
    st.enroll("sneaky", Role.ADULT, [_embed(np.full(16000, int(PAT * 3000), "<i2") / 32768)])
    st.mark_introduced("sneaky", by="alex", day="2026-12-31", at=2.0, account="k-alex")
    st.save(profiles)

    people = People(profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
    speakers = {
        s.identity: s.ceiling
        for s in people_speakers(
            people, Tier.RESTRICTED, ("k-someone",),
            roles=st.roles, introduced={"robin": "voice-robin-a1b2c3d4", "sneaky": "k-alex"},
        )
    }
    assert speakers["voice-robin-a1b2c3d4"] is Tier.RESTRICTED
    assert speakers["k-alex"] is Tier.ADULT  # configured account unaffected

    saved = SavedVoices(
        profiles, {"alex": "k-alex"}, "k-someone",
        lambda s, a: VoicePicker(_embed, s, a, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
    )
    cp = CeilingPicker(saved, people, private=False, unknown_ceiling=Tier.RESTRICTED, turn_source=lambda: TurnSource.WAKE)
    cp._load_store()
    assert cp.is_introduced_account("voice-robin-a1b2c3d4") is True
    assert cp.is_introduced_account("k-alex") is False
    assert cp.is_introduced_account("voice-nobody-00000000") is False


def test_review_admin_people_list_uses_policy_and_set_voice_kind_works(tmp_path: Path) -> None:
    rig = _Rig(tmp_path, default_kind=Role.TEEN)

    async def run() -> None:
        await rig.enroll_new("Robin", ROBIN, confirm=True)

    asyncio.run(run())
    sat_toml = (
        f'[device]\nhost = "127.0.0.1"\n'
        f'[room]\nname = "kitchen"\nkind = "shared"\naccount = "k-someone"\n'
        f'[core]\nurl = "ws://127.0.0.1:8765"\ndevice_id = "kitchen-sat"\ntoken_env = "T"\n'
        f'[stt]\nhost = "127.0.0.1"\nport = 10300\n'
        f'[tts]\nhost = "127.0.0.1"\nport = 10200\n'
        f'[people]\nprofiles = "{rig.profiles}"\nunknown = "k-someone"\naccounts = {{ alex = "k-alex" }}\n'
    )
    pol_dir = tmp_path / "policies"
    pol_dir.mkdir()
    lua_deny = pol_dir / "deny_timers.lua"
    lua_deny.write_text(
        'function decide(facts)\n'
        '  local r = delegate("builtin", facts)\n'
        '  r.caps = { "local_answer" }\n'
        '  return r\n'
        'end\n',
        encoding="utf-8",
    )
    household = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "llm": {"url": "http://127.0.0.1:8080", "model": "local"},
        "ha": {"url": "http://127.0.0.1:8123", "token": "tok", "dry_run": True},
        "policy": {"dir": str(pol_dir), "decisions": {"turn_access": {"engine": "lua", "file": "deny_timers.lua", "delegates": ["builtin"]}}},
        "devices": [{
            "device_id": "kitchen-sat",
            "token_sha256": "a" * 64,
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {"k-alex": {"person": "Alex", "ceiling": "adult"}},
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
    rights = {r["right"]: r for r in robin_row["rights"]}
    # Teen WEB_EGRESS must be "no", and the Lua script denying TIMERS must report "no" (NOT baseline "yes").
    assert rights["WEB_EGRESS"]["allowed"] is False and rights["WEB_EGRESS"]["answer"] == "no"
    assert rights["TIMERS"]["allowed"] is False and rights["TIMERS"]["answer"] == "no"
    assert rights["LOCAL_ANSWER"]["allowed"] is True and rights["LOCAL_ANSWER"]["answer"] == "yes"
    # Setting reflects the raw role baseline (not the core/script restriction).
    assert rights["TIMERS"]["setting"] is True

    # RealLive.set_voice_kind changes a voice-introduced profile's role and refuses configured accounts.
    live.set_voice_kind("kitchen-sat", "robin", "child")
    assert ProfileStore.load(rig.profiles).roles["robin"] is Role.CHILD
    from household_admin.store import Refused

    with pytest.raises(Refused):
        live.set_voice_kind("kitchen-sat", "alex", "child")
