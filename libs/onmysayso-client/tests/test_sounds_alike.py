"""``[people] sounds_alike``, through the same wiring as every satellite: it caps what a turn may do at the core, and changes nothing else."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from onmysayso_client import people as people_module
from onmysayso_client.hearing import Recorder
from onmysayso_client.people import People, build_people_wiring
from onmysayso_protocol.messages import SpeakerVoice, voice_is_assumed
from onmysayso_voice.speakerid.access import Cap
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier, VoiceChannel
from onmysayso_voice.transport import Speaker
from onmysayso_voice.transport.access import access_for

NAMED = (("alex", "sam"),)
ADULTS = {"alex": Role.ADULT, "sam": Role.ADULT, "kid": Role.CHILD}


def like(alex: float = 0.0, sam: float = 0.0, kid: float = 0.0, dana: float = 0.0, *, seconds: float = 3.0) -> bytes:
    """A turn exactly this much like each of them, and otherwise like nobody."""
    v = np.array([alex, sam, kid, dana])
    return np.resize(np.array([*v, max(0.0, 1 - float(v @ v)) ** 0.5]) * 8000, int(16000 * seconds)).astype("<i2").tobytes()


def embed(x: np.ndarray) -> np.ndarray:
    v = np.array([x[i::5].mean() for i in range(5)], float)
    return v / np.linalg.norm(v)


@dataclass
class Turn:
    account: str
    ceiling: Tier
    sure: bool  # enough for what only a recognized voice may do
    why: str
    reply: str
    core: Any  # what the core was given for it, None when it was answered here


@dataclass
class Device:
    folder: Path
    alike: tuple[tuple[str, ...], ...] = ()
    call: bool = False
    roles: dict[str, Role] = field(default_factory=lambda: dict(ADULTS))
    unknown: Tier = Tier.RESTRICTED
    private: bool = False
    learning: bool = False
    newcomer: bool = False
    recorder: Any = None

    def __post_init__(self) -> None:
        self.folder.mkdir()
        self.now, self.heard = 0.0, []
        channel, store = VoiceChannel.CALL if self.call else VoiceChannel.HOUSE, ProfileStore()
        for i, (name, role) in enumerate(self.roles.items()):
            store.enroll(name, role, [np.eye(5)[i]] * 2, channel=channel)
        store.save(self.folder / "v.npz")
        people = People(self.folder / "v.npz", "campplus", {n: f"k-{n}" for n in self.roles}, "k-someone", 0.4, 0.05, 180.0,
                        still_learning=self.learning, newcomers={"dana": "k-dana"} if self.newcomer else {}, sounds_alike=self.alike)
        device = self

        class Core:
            knows_voice_sessions = True

            async def reply(self, text: str, history: Any, access: Any, **_: Any) -> str:
                device.heard.append(access)
                return "from the core"

        self.picker, self.brain = build_people_wiring(
            people, Core(), private=self.private, unknown_ceiling=self.unknown, channel=channel, default_account_fallback=self.call,
            recorder=self.recorder, clock=lambda: self.now)

    async def say(self, pcm: bytes, text: str = "What time is it?", *, followup: bool = True) -> Turn:
        self.now += 3
        kw = {"default_speaker": Speaker("k-alex", Tier.ADULT), "followup": followup} if self.call else {}
        account = await self.picker.pick(pcm, text=text, **kw)
        known, ceiling, self.heard = self.picker.known_by, self.picker.ceiling, []
        reply = await self.brain.reply(text, [], replace(access_for(ceiling, None), person=account))
        voice = SpeakerVoice(how=known.how, why=known.why or None, nearest=known.nearest or None, saved=known.saved, alike=known.alike)
        return Turn(account, ceiling, not voice_is_assumed(voice), known.why, reply, self.heard[-1] if self.heard else None)

    def saved(self) -> dict[str, Role]:
        return dict(ProfileStore.load(self.folder / "v.npz").roles)


@pytest.fixture(autouse=True)
def _a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(people_module, "load_embedder", lambda model: embed)


@pytest.mark.parametrize("followup", [False, True])
@pytest.mark.parametrize("call", [False, True])
def test_a_turn_not_clearly_one_of_the_two_reaches_the_core_as_nobodys(tmp_path: Path, call: bool, followup: bool) -> None:
    async def go() -> None:
        near = like(alex=0.60, sam=0.52)
        plain = await Device(tmp_path / "plain", call=call).say(near, followup=followup)
        assert (plain.account, plain.sure) == ("k-alex", True)  # off unless it is asked for
        named = Device(tmp_path / "named", NAMED, call=call)
        turn = await named.say(near, followup=followup)
        assert (turn.account, turn.ceiling, turn.why, turn.sure) == ("k-someone", Tier.ADULT, "between_two", False)
        assert turn.core.person == "k-someone" and named.picker.known_by.between == ("alex", "sam")
        for clear in (like(alex=0.65, sam=0.52), like(alex=0.60, kid=0.52)):  # clearly ahead of sam; and the others as before
            assert (await named.say(clear, followup=followup)).account == "k-alex"

    asyncio.run(go())


@pytest.mark.parametrize(("sam", "most"), [(Role.CHILD, Tier.RESTRICTED), (Role.TEEN, Tier.TEEN)])
@pytest.mark.parametrize("call", [False, True])
def test_it_has_no_more_rights_than_the_lower_of_the_two(tmp_path: Path, call: bool, sam: Role, most: Tier) -> None:
    turn = asyncio.run(Device(tmp_path / "d", NAMED, call=call, roles=ADULTS | {"sam": sam}).say(like(alex=0.60, sam=0.52)))
    assert (turn.account, turn.ceiling) == ("k-someone", most)


def test_turns_judged_together_and_names_that_are_said_are_capped_too(tmp_path: Path) -> None:
    async def go() -> None:
        for named in ((), NAMED):
            together = Device(tmp_path / f"together{len(named)}", named, private=True)
            await together.say(like(alex=0.50, sam=0.49, seconds=0.7))
            # alone clearly alex, but too short; together with the turn before only just
            turn = await together.say(like(alex=0.65, sam=0.54, seconds=0.7))
            assert turn.account == ("k-someone" if named else "k-alex"), turn
            said = Device(tmp_path / f"said{len(named)}", named, learning=True)
            assert (await said.say(like(alex=0.35, sam=0.27), "This is Alex.")).account == ("k-someone" if named else "k-alex")

    asyncio.run(go())


def test_who_is_recorded_is_as_without_it(tmp_path: Path) -> None:
    class Kept(Recorder):
        def __init__(self) -> None:
            self.of: list[str] = []

        def recognized(self, account: str, *_: Any, **__: Any) -> None:
            self.of.append(account)

    kept = Kept()
    asyncio.run(Device(tmp_path / "d", NAMED, recorder=kept).say(like(alex=0.60, sam=0.52)))
    assert kept.of == ["k-alex"]


def test_an_introduction_goes_as_without_it(tmp_path: Path) -> None:
    """The adult who introduces somebody is still that adult when asked to confirm, and a weak yes after the other one spoke is still nobody's."""
    dana = like(dana=0.95)
    talk = [(like(alex=0.9), "Meet Dana."), (dana, "Yes, you can learn my voice."), *[(like(dana=0.95, seconds=8.0), "A long story about a walk.")] * 4,
            (like(alex=0.52, sam=0.60), "What is for dinner?"), (like(alex=0.36, sam=0.20, seconds=0.6), "Yes.")]

    async def go(alike: Any, *more: Any) -> tuple[list[str], dict[str, Role]]:
        device = Device(tmp_path / f"d{len(alike)}{len(more)}", alike, newcomer=True)
        return [(await device.say(*t)).reply for t in (*talk, *more)], device.saved()

    async def both() -> None:
        plain, named = await go(()), await go(NAMED)
        assert plain == named and "dana" not in named[1]
        sure = (like(alex=0.60, sam=0.52), "Yes, that was Dana.")  # not clearly alex for the core, but alex for the introduction
        plain, named = await go((), sure), await go(NAMED, sure)
        assert plain == named and "dana" in named[1]

    asyncio.run(both())


def _never_more(tmp_path: Path, seed: int, conversations: int) -> int:
    """The same conversations with and without it: what the setting lowered, once it is sure that it raised nothing and changed nothing else."""
    rng, lowered = np.random.default_rng(seed), 0
    much = [0.0, 0.05, 0.2, 0.28, 0.32, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
    words = ["What time is it?", "This is Alex.", "This is Sam.", "This is kid.", "Meet Dana.", "Yes, you can learn my voice.", "Yes.", "No.", "Who am I?",
             "A long story about a walk.", "Play my music.", "Yes, that was Dana.", "Forget Dana's voice."]

    async def talk(i: int) -> int:
        roles = ADULTS | {"sam": list(Role)[rng.integers(len(Role))]}
        kind = {"call": bool(rng.integers(2)), "unknown": list(Tier)[rng.integers(3)], "private": bool(rng.integers(2)), "learning": bool(rng.integers(2)),
                "newcomer": bool(rng.integers(2)), "roles": roles}
        plain, named = (Device(tmp_path / f"{seed}-{i}-{len(a)}", a, **kind) for a in ((), NAMED))
        said: list[Any] = [kind]
        less = 0
        for _ in range(8):
            r = rng.random()
            scores = dict(zip(("alex", "sam", "kid", "dana"), map(float, rng.choice(much, 4)), strict=True))
            if sum(v * v for v in scores.values()) > 0.97:
                scores = {n: v * 0.6 for n, v in scores.items()}
            if r < 0.25:
                scores = {"dana": 0.95}
            elif r < 0.4:
                scores = {"alex": 0.9}
            text, seconds, followup = words[rng.integers(len(words))], float(rng.choice([0.6, 1.5, 3.0, 8.0])), bool(rng.random() < 0.6)
            said.append((scores, seconds, text, followup))
            a, b = [await d.say(like(**scores, seconds=seconds), text, followup=followup) for d in (plain, named)]
            where = (a, b, said)
            assert b.ceiling <= a.ceiling, where
            assert a.sure or not b.sure, where
            assert b.account in (a.account, "k-someone"), where
            assert (named.picker.before_cap or b.account) == a.account, where
            assert b.reply == a.reply and (a.core is None) == (b.core is None), where
            if a.core is not None:
                assert b.core.caps & ~a.core.caps == Cap.NONE, where
                assert b.core.person in (a.core.person, "k-someone"), where
            for d in (plain, named):  # what it learns from practice is saved on the side
                if (job := getattr(d.brain, "_learning", None)) is not None:
                    await job
            assert named.saved() == plain.saved(), where
            less += b.ceiling < a.ceiling or b.account != a.account
        before, after = (ProfileStore.load(d.folder / "v.npz") for d in (plain, named))
        probe = embed(np.frombuffer(like(0.5, 0.5, 0.4, 0.3), "<i2").astype(float))
        for channel in VoiceChannel:
            assert before.scores(probe, channel=channel) == after.scores(probe, channel=channel), said
        return less

    for i in range(conversations):
        lowered += asyncio.run(talk(i))
    return lowered


def test_naming_people_as_alike_never_gives_a_turn_more_rights_and_changes_nothing_else(tmp_path: Path) -> None:
    assert _never_more(tmp_path, 7, 60)
