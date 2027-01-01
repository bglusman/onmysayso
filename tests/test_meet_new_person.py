"""Tests for introducing a brand-new name by voice ('Meet <name>') with default kind,
short voice-change window, confirmation rules, household settings, collision & daily limits,
shared voice file survival across satellites and restarts, core gateway enforcement, and admin removal.
"""

from __future__ import annotations

import asyncio
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, TurnSource
from onmysayso_client.people import People, people_section, voice_ceiling
from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap
from onmysayso_voice.speakerid.introduce import Introductions, _parse_change_kind, _parse_kind_answer, _too_similar_name
from onmysayso_voice.speakerid.picker import SavedVoices, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, Tier, VoiceChannel, voice_account
from onmysayso_voice.transport import Speaker

_ROOT = Path(__file__).resolve().parents[1]
_CORE = str(_ROOT / "core-py")
if _CORE not in sys.path:
    sys.path.append(_CORE)
_ADMIN = str(_ROOT / "apps" / "household-admin" / "src")
if _ADMIN not in sys.path:
    sys.path.append(_ADMIN)

from household.config import AttestedAccount, GatewayConfig  # noqa: E402
from household.gateway import MAX_DYNAMIC_SLOTS, GatewayRegistry  # noqa: E402
from household_admin.live import RealLive  # noqa: E402
from household_admin.operations.people import people_list  # noqa: E402
from household_admin.store import Draft  # noqa: E402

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

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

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
    ) -> None:
        self.profiles = tmp_path / "voices.npz"
        self.now = 100.0
        self.day = "2026-12-31"
        self.brain = _Brain()
        self.accounts = {"alex": "k-alex", **(extra_accounts or {})}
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

    def make_device(self, *, channel: VoiceChannel | None = None) -> Introductions:
        ch = self.channel if channel is None else channel

        def maker(store: ProfileStore, accounts: dict[str, str]) -> VoicePicker:
            return VoicePicker(
                _embed, store, accounts, "k-someone",
                policy=Policy(threshold=0.4, margin=0.05),
                channel=ch, clock=lambda: self.now,
            )

        return Introductions(
            self.brain, _embed, self.profiles, self.accounts, {}, "k-someone", maker,
            channel=ch,
            default_kind=self.default_kind,
            change_kind_s=self.change_kind_s,
            ask_kind=self.ask_kind,
            max_new_per_day=self.max_new_per_day,
            allow_new_names=self.allow_new_names,
            reserved_names=self.reserved_names,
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

        # Survives restart (fresh Introductions instance reading the same voices.npz).
        restarted = rig.make_device()
        assert await restarted.pick(_pcm(ROBIN), "hello") == voice_account("robin")

        # Shared across another satellite using the same voice file via SavedVoices + CeilingPicker.
        people = People(rig.profiles, "campplus", {"alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
        saved = SavedVoices(
            rig.profiles, {"alex": "k-alex"}, "k-someone",
            lambda s, a: VoicePicker(_embed, s, a, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        )
        cp = CeilingPicker(saved, people, private=False, unknown_ceiling=Tier.RESTRICTED, turn_source=lambda: TurnSource.WAKE)
        assert await cp.pick(_pcm(ROBIN)) == voice_account("robin")
        assert cp.ceiling is Tier.ADULT

        # Persisted metadata in ProfileStore.
        store = ProfileStore.load(rig.profiles)
        assert store.roles["robin"] is Role.ADULT
        assert store.introduced["robin"].account == voice_account("robin")
        assert store.introduced["robin"].by == "alex"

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
    ev = reg.identify("voice-robin", score=0.9, method="voice")
    assert ev is not None and ev.state == "identified"
    view = reg.view_for("voice-robin")
    assert view.person == "robin"
    assert view.ceiling == "adult"
    assert (view.caps & HIGH_HARM) == Cap.NONE
    assert view.caps == (PROFILES["adult"] & ~HIGH_HARM)

    # Collision with existing person or device is refused.
    assert reg.identify("voice-maya", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]
    assert reg.identify("voice-kitchen", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]
    # Disabled setting refuses voice-introduced accounts.
    cfg_off = GatewayConfig(attested_adult_caps="all", allow_voice_newcomers=False)
    reg_off = GatewayRegistry({"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")}, cfg_off)
    assert reg_off.identify("voice-robin", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]

    # Default kind configured as "child" caps gateway ceiling to child.
    cfg_child = GatewayConfig(voice_newcomer_default_kind="child")
    reg_child = GatewayRegistry({"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")}, cfg_child)
    assert reg_child.identify("voice-robin", score=0.9, method="voice").state == "identified"  # type: ignore[union-attr]
    assert reg_child.view_for("voice-robin").ceiling == "child"

    # Bounded dynamic slots per connection (just under and at limit).
    reg_cap = GatewayRegistry({"kitchen-maya": AttestedAccount(person="Maya", ceiling="adult")}, cfg)
    for i in range(MAX_DYNAMIC_SLOTS):
        acct = f"voice-p{chr(ord('a') + i // 26)}{chr(ord('a') + i % 26)}x"
        if i == MAX_DYNAMIC_SLOTS - 1:
            assert reg_cap.identify(acct, score=0.9, method="voice").state == "identified"  # type: ignore[union-attr]
        else:
            reg_cap.identify(acct, score=0.9, method="voice")
    assert reg_cap.identify("voice-overflow", score=0.9, method="voice").reason == "identify_refused"  # type: ignore[union-attr]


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
        assert picked == voice_account("robin")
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
    assert voice_ceiling(parsed_people, Tier.RESTRICTED, voice_account("robin"), {"robin": Role.CHILD},
                         recognized=True, introduced={"robin": voice_account("robin")}) is Tier.RESTRICTED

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
                "k-someone": {"person": "Unknown", "ceiling": "unknown"},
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

    live.forget_voice("kitchen-sat", "robin")
    store = ProfileStore.load(rig.profiles)
    assert "robin" not in store.roles and "robin" not in store.introduced
    listing_after = people_list(ctx, {})  # type: ignore[arg-type]
    assert not any(p["name"] == "Robin" for p in listing_after["people"])
