"""Regression tests for the seams between alike voices and calls (review-joined1.md)."""

from __future__ import annotations

import asyncio
import functools
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, TurnSource
from onmysayso_client.people import People
from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess
from onmysayso_voice.speakerid.introduce import EXPIRES_S, MOST_SILENCES, Introductions
from onmysayso_voice.speakerid.picker import KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role, Tier, VoiceChannel, _unit
from onmysayso_voice.transport.core import Speaker, VoiceCore
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber

YES = "Yes, you can learn my voice."


def sync(fn: Any) -> Any:
    @functools.wraps(fn)
    def run(**kwargs: Any) -> Any:
        return asyncio.run(fn(**kwargs))
    return run


def sound(voice: int, seconds: float = 8.0) -> bytes:
    return np.full(int(seconds * 16000), 1000 + voice, "<i2").tobytes()


def make_embed(vectors: dict[int, np.ndarray]):
    def emb(x: np.ndarray) -> np.ndarray:
        idx = round(float(np.mean(x)) * 32768) - 1000
        return vectors[idx].copy()
    return emb


def at_deg(deg: float, axis: tuple[int, int] = (0, 1)) -> np.ndarray:
    v = np.zeros(8, dtype=np.float64)
    v[axis[0]] = np.cos(np.radians(deg))
    v[axis[1]] = np.sin(np.radians(deg))
    return _unit(v)


def _access(person: str, profile: str = "adult", caps: Cap | None = None) -> TurnAccess:
    return TurnAccess(profile, PROFILES[profile] if caps is None else caps, DeviceProfile.SHARED, "voice", person)


class _RecordingBrain:
    accepts_stream = True

    def __init__(self, reply_text: str = "from the core") -> None:
        self.reply_text = reply_text
        self.asked: list[str] = []
        self.people: list[str] = []

    async def reply(self, text: str, history: list[dict[str, str]], access: Any, **kwargs: Any) -> str:
        self.asked.append(text)
        self.people.append(access.person)
        return self.reply_text


def _make_intro(
    path: Path,
    emb: Any,
    accounts: dict[str, str],
    newcomers: dict[str, str],
    *,
    channel: VoiceChannel = VoiceChannel.HOUSE,
    children: tuple[str, ...] = (),
    brain: _RecordingBrain | None = None,
    clock: Any = None,
) -> tuple[Introductions, _RecordingBrain]:
    b = brain or _RecordingBrain()
    intro = Introductions(
        b, emb, path, accounts, newcomers, "k-someone",
        lambda store, acc: VoicePicker(emb, store, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05), channel=channel),
        children=children, channel=channel, clock=clock or (lambda: 0.0),
    )
    return intro, b


# ------------------------------------------------------------------ P2-1a: collision across channels

@sync
async def test_p2_1_collision_with_call_only_voice_blocks_home_enrollment(tmp_path: Path) -> None:
    """Theo learned in a call; Ida (0.98 like Theo) introduced at home must NOT be saved."""
    alex_v = at_deg(0, (2, 3))
    theo_v = at_deg(0, (0, 1))
    ida_v = at_deg(11.5, (0, 1))  # cos(11.5 deg) ~= 0.980
    assert 0.97 < float(theo_v @ ida_v) < 0.99
    emb = make_embed({0: alex_v, 1: theo_v, 2: ida_v})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [alex_v, alex_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [theo_v, theo_v], channel=VoiceChannel.CALL)
    store.save(path)

    intro, _ = _make_intro(path, emb, {"alex": "k-alex"}, {"ida": "k-ida", "theo": "k-theo"}, channel=VoiceChannel.HOUSE)
    # Recognition at home never uses Theo's call print.
    assert await intro.pick(sound(1, 4.0), "Hello") == "k-someone"

    await intro.pick(sound(0, 4.0), "Meet Ida.")
    assert "Hi Ida" in await intro.reply("Meet Ida.", [], _access("k-alex"))
    await intro.pick(sound(2, 4.0), YES)
    assert "Thank you" in await intro.reply(YES, [], _access("k-someone"))
    replies = []
    for _ in range(9):
        await intro.pick(sound(2, 8.0), "A story.")
        r = await intro.reply("A story.", [], _access("k-someone"))
        replies.append(r)
        if "could not learn" in r:
            break
    assert not any("I know your voice now" in r for r in replies)
    assert any("too much like Theo" in r for r in replies)
    assert "ida" not in ProfileStore.load(path).roles
    # Theo at the room microphone must NOT become k-ida.
    assert await intro.pick(sound(1, 4.0), "What is on my calendar?") == "k-someone"


# ------------------------------------------------------------------ P2-1b: cross-channel identity check asks adult once

@sync
async def test_p2_1_cross_channel_identity_mismatch_asks_certain_introducer(tmp_path: Path) -> None:
    """Theo learned in a call; 'Meet Theo' at home with a different voice asks the introducing adult instead of
    saving silently or refusing for good; only the yes of the certain introducing adult saves it."""
    alex_v = at_deg(0, (2, 3))
    alex_weak = _unit(0.55 * alex_v + np.sqrt(1 - 0.55**2) * at_deg(0, (6, 7)))  # < KNOWN_WELL (0.65)
    theo_call = at_deg(0, (0, 1))
    theo_home = at_deg(0, (4, 5))  # orthogonal: completely different across channels
    stranger_v = at_deg(90, (4, 5))
    kid_v = at_deg(90, (6, 7))
    emb = make_embed({0: alex_v, 1: alex_weak, 2: theo_call, 3: theo_home, 4: stranger_v, 5: kid_v})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [alex_v, alex_v], channel=VoiceChannel.HOUSE)
    store.enroll("kid", Role.CHILD, [kid_v, kid_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [theo_call, theo_call], channel=VoiceChannel.CALL)
    store.save(path)

    # First sequence: certain introducer says YES after stranger, child, and weak adult fail.
    intro, _ = _make_intro(
        path, emb, {"alex": "k-alex", "kid": "k-kid"}, {"theo": "k-theo"},
        channel=VoiceChannel.HOUSE, children=("kid",),
    )
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], _access("k-alex"))
    await intro.pick(sound(3, 4.0), YES)
    assert "Thank you" in await intro.reply(YES, [], _access("k-someone"))
    asked = ""
    for _ in range(5):
        await intro.pick(sound(3, 8.0), "A story.")
        r = await intro.reply("A story.", [], _access("k-someone"))
        if "same person" in r:
            asked = r
            break
    assert asked == "Theo sounds different from the Theo I know from a call. Is it the same person?"
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)

    # Status question reports waiting for confirmation.
    await intro.pick(sound(0, 4.0), "Is Theo's voice ready?")
    status = await intro.reply("Is Theo's voice ready?", [], _access("k-alex"))
    assert "sounds different" in status and "waiting for Alex" in status

    # Stranger yes does NOT count.
    await intro.pick(sound(4, 4.0), "Yes.")
    assert "need Alex to confirm" in await intro.reply("Yes.", [], _access("k-someone"))
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)

    # Uncertain introducer (below KNOWN_WELL) yes explains why, ends the meeting, and leaves Theo as he was.
    acc_weak = await intro.pick(sound(1, 4.0), "Yes.")
    assert acc_weak == "k-someone"
    weak_out = await intro.reply("Yes.", [], _access("k-someone", "unknown"))
    assert weak_out == "I'm not sure enough that it's you, Alex, so I left Theo's voice as it was. You can try again later."
    assert "need to hear a little more" not in weak_out
    assert intro._meeting is None
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)

    # Fresh sequence: certain introducing adult yes DOES save Theo on HOUSE.
    intro_ok, _ = _make_intro(
        path, emb, {"alex": "k-alex", "kid": "k-kid"}, {"theo": "k-theo"},
        channel=VoiceChannel.HOUSE, children=("kid",),
    )
    await intro_ok.pick(sound(0, 4.0), "Meet Theo.")
    await intro_ok.reply("Meet Theo.", [], _access("k-alex"))
    await intro_ok.pick(sound(3, 4.0), YES)
    assert "Thank you" in await intro_ok.reply(YES, [], _access("k-someone"))
    for _ in range(5):
        await intro_ok.pick(sound(3, 8.0), "A story.")
        r = await intro_ok.reply("A story.", [], _access("k-someone"))
        if "same person" in r:
            break
    assert await intro_ok.pick(sound(0, 4.0), "Yes, it's the same person.") == "k-alex"
    done = await intro_ok.reply("Yes, it's the same person.", [], _access("k-alex"))
    assert "I know your voice now" in done
    assert ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)
    assert await intro_ok.pick(sound(3, 4.0), "What time is it?") == "k-theo"

    # Second sequence: child yes does NOT count, then introducer says NO -> nothing saved on HOUSE.
    path2 = tmp_path / "voices2.npz"
    store.save(path2)
    intro2, _ = _make_intro(
        path2, emb, {"alex": "k-alex", "kid": "k-kid"}, {"theo": "k-theo"},
        channel=VoiceChannel.HOUSE, children=("kid",),
    )
    await intro2.pick(sound(0, 4.0), "Meet Theo.")
    await intro2.reply("Meet Theo.", [], _access("k-alex"))
    await intro2.pick(sound(3, 4.0), YES)
    await intro2.reply(YES, [], _access("k-someone"))
    for _ in range(5):
        await intro2.pick(sound(3, 8.0), "A story.")
        r = await intro2.reply("A story.", [], _access("k-someone"))
        if "same person" in r:
            break
    await intro2.pick(sound(5, 4.0), "Yes.")
    assert "need Alex to confirm" in await intro2.reply("Yes.", [], _access("k-kid", "child"))
    assert not ProfileStore.load(path2).has_print_on("theo", VoiceChannel.HOUSE)
    assert await intro2.pick(sound(0, 4.0), "No.") == "k-alex"
    assert "saved nothing" in await intro2.reply("No.", [], _access("k-alex"))
    assert not ProfileStore.load(path2).has_print_on("theo", VoiceChannel.HOUSE)
    assert await intro2.pick(sound(3, 4.0), "What time is it?") == "k-someone"


@sync
async def test_p2_1_practice_mode_never_saves_cross_channel_mismatch(tmp_path: Path) -> None:
    """In practice mode there is no introducer to ask, so a cross-channel mismatch is refused, never saved."""
    theo_call = at_deg(0, (0, 1))
    theo_home = at_deg(0, (4, 5))
    emb = make_embed({0: theo_home})
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("theo", Role.ADULT, [theo_call, theo_call], channel=VoiceChannel.CALL)
    store.save(path)

    intro, _ = _make_intro(path, emb, {"theo": "k-theo"}, {}, channel=VoiceChannel.HOUSE)
    clips = [np.frombuffer(sound(0, 8.0), "<i2").astype(np.float32) / 32768] * 2
    assert intro._learn("theo", clips, practice=True) == "theo"
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)


# ------------------------------------------------------------------ P2-2: CallAccountPicker shared guards

@sync
async def test_p2_2_call_account_picker_matches_ceiling_picker_guards(tmp_path: Path) -> None:
    """CallAccountPicker enforces between and meeting_restricted via the same shared function as CeilingPicker."""
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    v = at_deg(0, (0, 1))
    store.enroll("kael", Role.ADULT, [v])
    store.enroll("rina", Role.ADULT, [v])
    store.enroll("maya", Role.CHILD, [v])
    store.save(path)
    people = People(path, "campplus", {"kael": "k-kael", "rina": "k-rina", "maya": "k-maya"}, "k-someone",
                    0.4, 0.05, 180.0, children=("maya",))

    class StubInner:
        accepts_defer = True

        def __init__(self, account: str, known: KnownBy, *, meeting_restricted: bool = False) -> None:
            self._account, self.known_by, self.meeting_restricted = account, known, meeting_restricted
            self.certain = known.how == "voice"

        async def pick(self, _pcm: bytes, **_kw: Any) -> str:
            return self._account

    caller_adult = Speaker("k-kael", Tier.ADULT)
    caller_child = Speaker("k-maya", Tier.RESTRICTED)

    cases = [
        # (account, known, meeting_restricted, unknown_ceiling, default_speaker, exp_account, exp_ceiling, exp_room_ceiling)
        ("k-kael", KnownBy("none", "between_two", between=("kael", "maya")), False, Tier.ADULT, caller_adult, "k-someone", Tier.RESTRICTED, Tier.RESTRICTED),
        ("k-kael", KnownBy("none", "between_two", between=("kael", "rina")), False, Tier.RESTRICTED, caller_adult, "k-someone", Tier.ADULT, Tier.RESTRICTED),
        ("k-kael", KnownBy("none", "between_two", between=("kael", "rina")), False, Tier.ADULT, caller_adult, "k-someone", Tier.ADULT, Tier.ADULT),
        ("k-kael", KnownBy("none", "between_two", between=("kael", "rina")), False, Tier.ADULT, caller_child, "k-someone", Tier.RESTRICTED, Tier.ADULT),
        ("k-kael", KnownBy("none", "between_two", between=()), False, Tier.ADULT, caller_adult, "k-someone", Tier.RESTRICTED, Tier.RESTRICTED),
        ("k-kael", KnownBy("voice", ""), True, Tier.ADULT, caller_adult, "k-someone", Tier.RESTRICTED, Tier.RESTRICTED),
        ("k-someone", KnownBy("none", "not_alike"), False, Tier.ADULT, caller_adult, "k-kael", Tier.ADULT, Tier.ADULT),
    ]
    for acc, known, mr, unk_ceil, default_sp, exp_acc, exp_ceil, exp_room_ceil in cases:
        inner = StubInner(acc, known, meeting_restricted=mr)
        cp = CeilingPicker(inner, people, private=False, unknown_ceiling=unk_ceil, turn_source=lambda: TurnSource.WAKE)
        call_p = CallAccountPicker(inner, people, unknown_ceiling=unk_ceil)
        cp_acc = await cp.pick(b"")
        call_acc = await call_p.pick(b"", default_speaker=default_sp)
        assert (call_acc, call_p.ceiling) == (exp_acc, exp_ceil)
        assert cp.ceiling == exp_room_ceil
        if not (known.why == "not_alike" and not mr):
            assert cp_acc == call_acc == "k-someone"


# ------------------------------------------------------------------ P2-3: untold results restored when unheard

@sync
async def test_p2_3_untold_result_restored_when_superseded_without_stream() -> None:
    """When stream_first_sentence=False and the turn holding an untold result is superseded before playback finishes,
    it comes back for the next turn with enough rights, is never told to fewer rights, and is never told twice."""
    from onmysayso_voice.transport.core import _SpeakerState

    sp = Speaker("alice", Tier.ADULT)
    kid = Speaker("alice", Tier.RESTRICTED)
    tts = StubSynthesizer()
    core = VoiceCore(
        transcriber=StubTranscriber("what time is it"),
        synthesizer=tts,
        brain=StubBrain("It is noon."),
        guard_s=0,
        stream_first_sentence=False,
    )
    core._untold[sp.identity] = [("I couldn't turn off the oven.", Cap.DEVICE_CONTROL, core._clock() + 60, True, False)]

    # Turn 1 calls with_untold (removing the entry), then gets superseded while waiting for _floor -> MUST restore.
    st1 = _SpeakerState(active_gen=1)
    async with core._floor:
        t1 = asyncio.create_task(core._turn_body(
            FakeTransport(), sp, b"", None, core._clock(), {}, (), [],
            heard_text="what time is it", state=st1, gen=1,
        ))
        for _ in range(50):
            if core._untold.get(sp.identity) is None or t1.done():
                break
            await asyncio.sleep(0.005)
        assert not t1.done(), f"t1 ended early: {t1.result()!r}"
        assert core._untold.get(sp.identity) is None  # with_untold already popped it
        st1.superseded.add(1)
    res1 = await t1
    assert res1 == "superseded"
    assert [e[0] for e in core._untold.get(sp.identity, ())] == ["I couldn't turn off the oven."]

    # Turn 2 with fewer rights (child) must NOT hear or drop it.
    st2 = _SpeakerState(active_gen=2)
    res2 = await core._turn_body(
        FakeTransport(), kid, b"", None, core._clock(), {}, (), [],
        heard_text="what time is it", state=st2, gen=2,
    )
    assert res2 == "heard"
    assert tts.said[-1] == "It is noon."
    assert [e[0] for e in core._untold.get(sp.identity, ())] == ["I couldn't turn off the oven."]

    # Turn 3 (adult, heard) hears it ONCE.
    st3 = _SpeakerState(active_gen=3)
    res3 = await core._turn_body(
        FakeTransport(), sp, b"", None, core._clock(), {}, (), [],
        heard_text="what time is it", state=st3, gen=3,
    )
    assert res3 == "heard"
    assert tts.said[-1] == "I couldn't turn off the oven. It is noon."
    assert core._untold.get(sp.identity) is None

    # Turn 4 (adult, heard) does NOT tell it a second time.
    st4 = _SpeakerState(active_gen=4)
    res4 = await core._turn_body(
        FakeTransport(), sp, b"", None, core._clock(), {}, (), [],
        heard_text="what time is it", state=st4, gen=4,
    )
    assert res4 == "heard"
    assert tts.said[-1] == "It is noon."


@sync
async def test_p2_3_untold_result_stream_mode_restored_on_cancel_and_not_doubled_when_heard() -> None:
    """With stream_first_sentence=True: cancelled before untold finishes playing -> restored;
    heard in sentence 1 before sentence 2 is cut -> NOT restored (never told twice)."""
    from onmysayso_voice.transport.core import _SpeakerState

    sp = Speaker("alice", Tier.ADULT)

    # Case A: stream calls on_delta (popping untold), then brain is cancelled before anything plays.
    class _CancelAfterDelta:
        accepts_stream = True

        async def reply(self, text: str, history: Any, access: Any, **kwargs: Any) -> str:
            kwargs["on_delta"]("Dinner is at seven. ")
            raise asyncio.CancelledError

    core_a = VoiceCore(
        transcriber=StubTranscriber("when is dinner"),
        synthesizer=StubSynthesizer(),
        brain=_CancelAfterDelta(),
        guard_s=0,
        stream_first_sentence=True,
        wait_sign_s=0,
    )
    core_a._untold[sp.identity] = [("I couldn't turn off the oven.", Cap.DEVICE_CONTROL, core_a._clock() + 60, True, False)]
    st_a = _SpeakerState(active_gen=1)
    st_a.superseded.add(1)
    with pytest.raises(asyncio.CancelledError):
        await core_a._turn_body(
            FakeTransport(), sp, b"", None, core_a._clock(), {}, (), [],
            heard_text="when is dinner", state=st_a, gen=1,
        )
    assert [e[0] for e in core_a._untold.get(sp.identity, ())] == ["I couldn't turn off the oven."]

    # Case B: sentence 1 (containing untold) finished playing; sentence 2 fails/is cut -> NOT restored.
    class _TwoPartBrain:
        accepts_stream = True

        async def reply(self, text: str, history: Any, access: Any, **kwargs: Any) -> str:
            kwargs["on_delta"]("Dinner is at seven.")
            # until the first playback has ended and been counted as heard: the floor is given up only after that
            async with asyncio.timeout(10):
                while not (call_b.drains and not core_b._floor.locked()):  # noqa: ASYNC110 - nothing to await on
                    await asyncio.sleep(0.01)
            return "Dinner is at seven."

    class _CutSecondSynth:
        sample_rate = 16000

        def __init__(self) -> None:
            self.calls = 0

        async def synthesize_pcm(self, text: str):
            self.calls += 1
            if self.calls == 2:
                raise asyncio.CancelledError
            yield b"\x00\x01" * 800

    call_b = FakeTransport()
    core_b = VoiceCore(
        transcriber=StubTranscriber("when is dinner"),
        synthesizer=_CutSecondSynth(),
        brain=_TwoPartBrain(),
        guard_s=0,
        stream_first_sentence=True,
        wait_sign_s=0,
    )
    core_b._untold[sp.identity] = [("I couldn't turn off the oven.", Cap.DEVICE_CONTROL, core_b._clock() + 60, True, False)]
    st_b = _SpeakerState(active_gen=1)
    heard = await core_b._turn_body(
        call_b, sp, b"", None, core_b._clock(), {}, (), [],
        heard_text="when is dinner", state=st_b, gen=1,
    )
    assert heard == "cut"
    assert core_b._untold.get(sp.identity) is None


# ------------------------------------------------------------------ P2-4: cut save queues notice for person or introducer

@sync
async def test_p2_4_cut_save_queues_outcome_notice_for_person_or_introducer_only(tmp_path: Path) -> None:
    """When a save finishes after its turn was cut, _reconcile_learn queues the outcome notice for the person
    concerned or the introducer, never for a child or stranger, and restores it if playback was cut."""
    alex_v = at_deg(0, (0, 1))
    theo_v = at_deg(0, (2, 3))
    kid_v = at_deg(0, (4, 5))
    emb = make_embed({0: alex_v, 1: theo_v, 2: kid_v})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [alex_v, alex_v], channel=VoiceChannel.HOUSE)
    store.enroll("kid", Role.CHILD, [kid_v, kid_v], channel=VoiceChannel.HOUSE)
    store.save(path)

    intro, _ = _make_intro(
        path, emb, {"alex": "k-alex", "kid": "k-kid"}, {"theo": "k-theo"},
        channel=VoiceChannel.HOUSE, children=("kid",),
    )
    loop = asyncio.get_running_loop()
    in_learn = asyncio.Event()
    release = threading.Event()
    real_learn = intro._learn

    def blocked_learn(name: str, clips: list[np.ndarray], **kw: Any) -> str | None:
        loop.call_soon_threadsafe(in_learn.set)
        release.wait(timeout=5.0)
        return real_learn(name, clips, **kw)

    intro._learn = blocked_learn  # type: ignore[method-assign]
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], _access("k-alex"))
    assert intro._meeting is not None
    intro._meeting.agreed = True
    intro._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2").astype(np.float32) / 32768 for _ in range(4)]
    intro._meeting.marks = [theo_v]
    intro._meeting.turns = 4
    intro._meeting.awaiting_introducer = True
    intro._meeting.ask = "I'm about to remember this voice as Theo. Alex, was that Theo speaking?"

    assert await intro.pick(sound(0, 4.0), "Yes.") == "k-alex"
    turn = asyncio.create_task(intro.reply("Yes.", [], _access("k-alex")))
    await asyncio.wait_for(in_learn.wait(), timeout=2.0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    release.set()
    for _ in range(200):
        if intro._meeting is None and "theo" in ProfileStore.load(path).roles:
            break
        await asyncio.sleep(0.01)
    assert intro._meeting is None
    assert "theo" in ProfileStore.load(path).roles

    # Child and stranger do NOT get or consume the notice.
    assert intro.take_notice("k-kid") == ""
    assert intro.take_notice("k-someone") == ""

    # The person concerned (Theo) gets the newcomer line; introducer (Alex) gets their own line.
    # Neither consumes the other's; if unheard, restore_notice puts only that person's back.
    notice = intro.take_notice("k-theo")
    assert notice == "Thank you, Theo! I know your voice now. You can ask me anything you like."
    assert intro.take_notice("k-theo") == ""
    intro.restore_notice("k-theo", notice)
    assert intro.take_notice("k-alex") == "I know Theo's voice now."
    assert intro.take_notice("k-alex") == ""
    assert intro.take_notice("k-theo") == "Thank you, Theo! I know your voice now. You can ask me anything you like."
    assert intro.take_notice("k-theo") == ""


# ------------------------------------------------------------------ P3-1, P3-2, P3-3

@sync
async def test_p3_1_status_and_this_is_theo_answer_for_this_channel(tmp_path: Path) -> None:
    """For Theo known only from calls: at home, 'Is Theo's voice ready?' says he's known from calls, not this room;
    a child gets refused; 'This is Theo.' starts an introduction instead of going to the core."""
    alex_v = at_deg(0, (0, 1))
    kid_v = at_deg(0, (2, 3))
    theo_call = at_deg(0, (4, 5))
    emb = make_embed({0: alex_v, 1: kid_v, 2: theo_call})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [alex_v, alex_v], channel=VoiceChannel.HOUSE)
    store.enroll("kid", Role.CHILD, [kid_v, kid_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [theo_call, theo_call], channel=VoiceChannel.CALL)
    store.save(path)

    intro, brain = _make_intro(
        path, emb, {"alex": "k-alex", "kid": "k-kid"}, {"theo": "k-theo"},
        channel=VoiceChannel.HOUSE, children=("kid",),
    )
    # Adult asks status at home.
    await intro.pick(sound(0, 4.0), "Is Theo's voice ready?")
    assert await intro.reply("Is Theo's voice ready?", [], _access("k-alex")) == (
        "I know Theo's voice from calls, not from this room yet: say meet Theo."
    )
    # Child asks status at home -> refused without leaking call knowledge.
    await intro.pick(sound(1, 4.0), "Is Theo's voice ready?")
    kid_status = await intro.reply("Is Theo's voice ready?", [], _access("k-kid", "child"))
    assert "Only an adult" in kid_status and "calls" not in kid_status
    # Adult says "This is Theo." at home -> starts an introduction instead of going to the core.
    await intro.pick(sound(0, 4.0), "This is Theo.")
    out = await intro.reply("This is Theo.", [], _access("k-alex"))
    assert "Hi Theo" in out and brain.asked == []


@sync
async def test_p3_2_in_call_unknown_voice_is_not_caller_for_status_questions(tmp_path: Path) -> None:
    """In a call, a stranger's voice falling back to Robin's account via CallAccountPicker must NOT count as Robin
    for status questions."""
    robin_v = at_deg(0, (0, 1))
    stranger_v = at_deg(0, (4, 5))
    emb = make_embed({0: robin_v, 1: stranger_v})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("robin", Role.ADULT, [robin_v, robin_v], channel=VoiceChannel.CALL)
    store.save(path)

    people = People(path, "campplus", {"robin": "k-robin"}, "k-someone", 0.4, 0.05, 180.0)
    intro, _ = _make_intro(path, emb, {"robin": "k-robin"}, {}, channel=VoiceChannel.CALL)
    call_picker = CallAccountPicker(intro, people, unknown_ceiling=Tier.RESTRICTED)
    caller = Speaker("k-robin", Tier.ADULT)

    # Stranger speaks in Robin's call: CallAccountPicker returns k-robin, but intro.known_by.how is "none".
    picked = await call_picker.pick(sound(1, 4.0), text="Is Robin's voice ready?", default_speaker=caller)
    assert picked == "k-robin"
    reply = await intro.reply("Is Robin's voice ready?", [], _access(picked))
    assert "Only an adult I recognize" in reply
    assert "Yes, I already know Robin's voice" not in reply

    # Recognized Robin gets the real answer.
    picked_r = await call_picker.pick(sound(0, 4.0), text="Is Robin's voice ready?", default_speaker=caller)
    assert picked_r == "k-robin"
    assert await intro.reply("Is Robin's voice ready?", [], _access(picked_r)) == "Yes, I already know Robin's voice."


@sync
async def test_p2_4_cut_save_cross_channel_mismatch_queues_question_for_introducer(tmp_path: Path) -> None:
    """When a cross-channel save finishes after its turn was cut, _reconcile_learn keeps the meeting open and queues
    the confirmation question ONLY for the introducing adult."""
    alex_v = at_deg(0, (2, 3))
    theo_call = at_deg(0, (0, 1))
    theo_home = at_deg(0, (4, 5))
    emb = make_embed({0: alex_v, 1: theo_call, 2: theo_home})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [alex_v, alex_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [theo_call, theo_call], channel=VoiceChannel.CALL)
    store.save(path)

    intro, _ = _make_intro(path, emb, {"alex": "k-alex"}, {"theo": "k-theo"}, channel=VoiceChannel.HOUSE)
    loop = asyncio.get_running_loop()
    in_learn = asyncio.Event()
    release = threading.Event()
    real_learn = intro._learn

    def blocked_learn(name: str, clips: list[np.ndarray], **kw: Any) -> str | None:
        loop.call_soon_threadsafe(in_learn.set)
        release.wait(timeout=5.0)
        return real_learn(name, clips, **kw)

    intro._learn = blocked_learn  # type: ignore[method-assign]
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], _access("k-alex"))
    assert intro._meeting is not None
    intro._meeting.agreed = True
    intro._meeting.clips = [np.frombuffer(sound(2, 8.0), "<i2").astype(np.float32) / 32768 for _ in range(4)]
    intro._meeting.marks = [theo_home]
    intro._meeting.turns = 4

    turn = asyncio.create_task(intro.reply("Skip.", [], _access("k-someone", "unknown")))
    await asyncio.wait_for(in_learn.wait(), timeout=2.0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    release.set()
    for _ in range(200):
        if intro._meeting is not None and intro._meeting.awaiting_same_person:
            break
        await asyncio.sleep(0.01)
    assert intro._meeting is not None and intro._meeting.awaiting_same_person is True
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)
    assert intro.take_notice("k-someone") == ""
    assert intro.take_notice("k-theo") == ""
    # Not queued as an outcome notice; re-ask delivers it once when Alex asks for the time.
    assert intro.take_notice("k-alex") == ""
    await intro.pick(sound(0, 4.0), "What time is it?")
    assert await intro.reply("What time is it?", [], _access("k-alex")) == "from the core"
    assert intro.take_notice("k-alex") == "Theo sounds different from the Theo I know from a call. Is it the same person?"
    assert intro.take_notice("k-alex") == ""


@sync
async def test_p3_1_reverse_home_only_voice_status_in_call(tmp_path: Path) -> None:
    """In a call, for Theo known only from home, status answers for THIS channel."""
    alex_v = at_deg(0, (0, 1))
    theo_home = at_deg(0, (4, 5))
    emb = make_embed({0: alex_v, 1: theo_home})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [alex_v, alex_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [theo_home, theo_home], channel=VoiceChannel.HOUSE)
    store.save(path)

    intro, _ = _make_intro(path, emb, {"alex": "k-alex"}, {"theo": "k-theo"}, channel=VoiceChannel.CALL)
    await intro.pick(sound(0, 4.0), "Is Theo's voice ready?")
    assert await intro.reply("Is Theo's voice ready?", [], _access("k-alex")) == (
        "I know Theo's voice from home, not from calls yet: say meet Theo."
    )


def test_p3_3_practice_call_print_never_replaces_deliberate_house_prints() -> None:
    """One practice print picked up in passing in a call must not push out deliberate house prints for calls."""
    house_v = at_deg(0, (0, 1))
    call_practice_v = at_deg(0, (2, 3))
    call_deliberate_v = at_deg(0, (4, 5))

    store = ProfileStore()
    store.enroll("theo", Role.ADULT, [house_v, house_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [call_practice_v], add=True, practice=True, channel=VoiceChannel.CALL)

    # Deliberate house print is STILL active for CALL alongside the practice print.
    assert store.scores(house_v, channel=VoiceChannel.CALL)["theo"] > 0.99
    assert len(store.prints_for("theo", VoiceChannel.CALL)) == 2
    assert len(store.clip_groups_of("theo", VoiceChannel.CALL)) == 2
    # HOUSE still never uses CALL prints.
    assert store.scores(call_practice_v, channel=VoiceChannel.HOUSE)["theo"] < 0.01

    # Once a deliberate CALL print is added, CALL prints replace HOUSE prints.
    store.enroll("theo", Role.ADULT, [call_deliberate_v], add=True, practice=False, channel=VoiceChannel.CALL)
    assert store.scores(call_deliberate_v, channel=VoiceChannel.CALL)["theo"] > 0.99
    assert store.scores(house_v, channel=VoiceChannel.CALL)["theo"] < 0.01


# ------------------------------------------------------------------ calls6: last points where voices and calls meet

async def _start_cut_mismatch_meeting(
    tmp_path: Path,
    *,
    clock: Any,
    name: str = "voices.npz",
) -> tuple[Introductions, Path, dict[int, np.ndarray]]:
    kael_v = at_deg(0, (2, 3))
    kael_weak = _unit(0.55 * kael_v + np.sqrt(1 - 0.55**2) * at_deg(0, (6, 7)))
    theo_call = at_deg(0, (0, 1))
    theo_home = at_deg(0, (4, 5))
    vecs = {0: kael_v, 1: kael_weak, 2: theo_call, 3: theo_home}
    emb = make_embed(vecs)

    path = tmp_path / name
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [theo_call, theo_call], channel=VoiceChannel.CALL)
    store.save(path)

    intro, _ = _make_intro(path, emb, {"kael": "k-kael"}, {"theo": "k-theo"}, channel=VoiceChannel.HOUSE, clock=clock)
    loop = asyncio.get_running_loop()
    in_learn = asyncio.Event()
    release = threading.Event()
    real_learn = intro._learn

    def blocked_learn(vname: str, clips: list[np.ndarray], **kw: Any) -> str | None:
        loop.call_soon_threadsafe(in_learn.set)
        release.wait(timeout=5.0)
        return real_learn(vname, clips, **kw)

    intro._learn = blocked_learn  # type: ignore[method-assign]
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], _access("k-kael"))
    assert intro._meeting is not None
    intro._meeting.agreed = True
    intro._meeting.clips = [np.frombuffer(sound(3, 8.0), "<i2").astype(np.float32) / 32768 for _ in range(4)]
    intro._meeting.marks = [theo_home]
    intro._meeting.turns = 4

    turn = asyncio.create_task(intro.reply("Skip.", [], _access("k-someone", "unknown")))
    await asyncio.wait_for(in_learn.wait(), timeout=2.0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    release.set()
    for _ in range(200):
        if intro._meeting is not None and intro._meeting.awaiting_same_person:
            break
        await asyncio.sleep(0.01)
    assert intro._meeting is not None and intro._meeting.awaiting_same_person is True
    return intro, path, vecs


@sync
async def test_calls6_1_mismatch_question_reasked_once_and_dropped_on_stop_or_expiry(tmp_path: Path) -> None:
    """Item 1: _reconcile_learn never queues 'Is it the same person?' as an outcome notice. Kael asks for the time
    and hears it once via reask; after 'stop' and after expiry Kael never hears it again."""
    # Sequence A: open -> ask time (hears once) -> stop -> never again.
    now = [100.0]
    intro_a, _path_a, _ = await _start_cut_mismatch_meeting(tmp_path, clock=lambda: now[0], name="a.npz")
    assert intro_a.take_notice("k-kael") == ""
    await intro_a.pick(sound(0, 4.0), "What time is it?")
    assert await intro_a.reply("What time is it?", [], _access("k-kael")) == "from the core"
    notice = intro_a.take_notice("k-kael")
    expected_q = "Theo sounds different from the Theo I know from a call. Is it the same person?"
    assert notice == expected_q
    assert notice.count("Is it the same person?") == 1
    assert intro_a.take_notice("k-kael") == ""
    await intro_a.pick(sound(0, 4.0), "Stop.")
    assert "stopped" in (await intro_a.reply("Stop.", [], _access("k-kael"))).lower()
    assert intro_a.take_notice("k-kael") == ""
    await intro_a.pick(sound(0, 4.0), "What time is it?")
    await intro_a.reply("What time is it?", [], _access("k-kael"))
    assert "same person" not in intro_a.take_notice("k-kael")

    # Sequence B: open -> stop before any turn -> never heard.
    intro_b, _path_b, _ = await _start_cut_mismatch_meeting(tmp_path, clock=lambda: now[0], name="b.npz")
    await intro_b.pick(sound(0, 4.0), "Stop.")
    await intro_b.reply("Stop.", [], _access("k-kael"))
    assert intro_b.take_notice("k-kael") == ""
    await intro_b.pick(sound(0, 4.0), "What time is it?")
    await intro_b.reply("What time is it?", [], _access("k-kael"))
    assert "same person" not in intro_b.take_notice("k-kael")

    # Sequence C: open -> expire -> expiry notice only, never the question.
    now_c = [100.0]
    intro_c, _path_c, _ = await _start_cut_mismatch_meeting(tmp_path, clock=lambda: now_c[0], name="c.npz")
    now_c[0] += EXPIRES_S + 1.0
    await intro_c.pick(sound(0, 4.0), "What time is it?")
    await intro_c.reply("What time is it?", [], _access("k-kael"))
    after_exp = intro_c.take_notice("k-kael")
    assert "ran out of time" in after_exp and "same person" not in after_exp
    assert intro_c.take_notice("k-kael") == ""


@sync
async def test_calls6_2_outcome_notices_ttl_separate_lines_and_call_stranger_fallback(tmp_path: Path) -> None:
    """Item 2: outcome notices live at most EXPIRES_S; newcomer gets their own line and introducer gets
    'I know Theo's voice now.'; each is told once whoever speaks first; a stranger falling back to the caller's
    account in a call hears neither and consumes neither."""
    kael_v = at_deg(0, (0, 1))
    theo_v = at_deg(0, (2, 3))
    stranger_v = at_deg(0, (4, 5))
    emb = make_embed({0: kael_v, 1: theo_v, 2: stranger_v})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v], channel=VoiceChannel.CALL)
    store.save(path)

    async def finish_cut_save(now: list[float], db: Path) -> Introductions:
        intro, _ = _make_intro(db, emb, {"kael": "k-kael"}, {"theo": "k-theo"}, channel=VoiceChannel.CALL, clock=lambda: now[0])
        loop = asyncio.get_running_loop()
        in_learn = asyncio.Event()
        release = threading.Event()
        real_learn = intro._learn

        def blocked_learn(vname: str, clips: list[np.ndarray], **kw: Any) -> str | None:
            loop.call_soon_threadsafe(in_learn.set)
            release.wait(timeout=5.0)
            return real_learn(vname, clips, **kw)

        intro._learn = blocked_learn  # type: ignore[method-assign]
        await intro.pick(sound(0, 4.0), "Meet Theo.")
        await intro.reply("Meet Theo.", [], _access("k-kael"))
        assert intro._meeting is not None
        intro._meeting.agreed = True
        intro._meeting.clips = [np.frombuffer(sound(1, 8.0), "<i2").astype(np.float32) / 32768 for _ in range(4)]
        intro._meeting.marks = [theo_v]
        intro._meeting.turns = 4
        intro._meeting.awaiting_introducer = True
        intro._meeting.ask = "I'm about to remember this voice as Theo. Kael, was that Theo speaking?"
        assert await intro.pick(sound(0, 4.0), "Yes.") == "k-kael"
        turn = asyncio.create_task(intro.reply("Yes.", [], _access("k-kael")))
        await asyncio.wait_for(in_learn.wait(), timeout=2.0)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        release.set()
        for _ in range(200):
            if intro._meeting is None and "theo" in ProfileStore.load(db).roles:
                break
            await asyncio.sleep(0.01)
        assert intro._meeting is None
        return intro

    # Case A: introducer speaks first, newcomer speaks second; stranger in call hears neither and consumes neither.
    now_a = [200.0]
    db_a = tmp_path / "call_a.npz"
    store.save(db_a)
    intro_a = await finish_cut_save(now_a, db_a)
    people_a = People(db_a, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0, newcomers={"theo": "k-theo"})
    call_p = CallAccountPicker(intro_a, people_a, unknown_ceiling=Tier.RESTRICTED)
    caller_kael = Speaker("k-kael", Tier.ADULT)
    caller_theo = Speaker("k-theo", Tier.ADULT)

    # Stranger falling back to Kael's account hears neither.
    picked = await call_p.pick(sound(2, 4.0), text="What time is it?", default_speaker=caller_kael)
    assert picked == "k-kael"
    await intro_a.reply("What time is it?", [], _access(picked))
    assert intro_a.take_notice("k-kael") == ""

    # Stranger falling back to Theo's account hears neither.
    picked = await call_p.pick(sound(2, 4.0), text="What time is it?", default_speaker=caller_theo)
    assert picked == "k-theo"
    await intro_a.reply("What time is it?", [], _access(picked))
    assert intro_a.take_notice("k-theo") == ""

    # Real Kael speaks first -> gets introducer's line once; Theo's line is untouched.
    picked = await call_p.pick(sound(0, 4.0), text="What time is it?", default_speaker=caller_kael)
    assert picked == "k-kael"
    await intro_a.reply("What time is it?", [], _access(picked))
    assert intro_a.take_notice("k-kael") == "I know Theo's voice now."
    assert intro_a.take_notice("k-kael") == ""

    # Real Theo speaks second -> gets newcomer's line once.
    picked = await call_p.pick(sound(1, 4.0), text="What time is it?", default_speaker=caller_theo)
    assert picked == "k-theo"
    await intro_a.reply("What time is it?", [], _access(picked))
    assert intro_a.take_notice("k-theo") == "Thank you, Theo! I know your voice now. You can ask me anything you like."
    assert intro_a.take_notice("k-theo") == ""

    # Case B: newcomer speaks first, introducer speaks second, just under EXPIRES_S.
    now_b = [200.0]
    db_b = tmp_path / "call_b.npz"
    store.save(db_b)
    intro_b = await finish_cut_save(now_b, db_b)
    now_b[0] = 200.0 + EXPIRES_S - 1.0
    assert intro_b.take_notice("k-theo") == "Thank you, Theo! I know your voice now. You can ask me anything you like."
    assert intro_b.take_notice("k-theo") == ""
    assert intro_b.take_notice("k-kael") == "I know Theo's voice now."
    assert intro_b.take_notice("k-kael") == ""

    # Case C: past EXPIRES_S, both outcome notices are dropped (and restore_notice does not revive expired ones).
    now_c = [200.0]
    db_c = tmp_path / "call_c.npz"
    store.save(db_c)
    intro_c = await finish_cut_save(now_c, db_c)
    now_c[0] = 200.0 + EXPIRES_S + 0.1
    assert intro_c.take_notice("k-theo") == ""
    assert intro_c.take_notice("k-kael") == ""

    now_d = [200.0]
    db_d = tmp_path / "call_d.npz"
    store.save(db_d)
    intro_d = await finish_cut_save(now_d, db_d)
    saved_notice = intro_d.take_notice("k-theo")
    assert "I know your voice now" in saved_notice
    now_d[0] = 200.0 + EXPIRES_S + 0.1
    intro_d.restore_notice("k-theo", saved_notice)
    assert all(frozenset({"k-theo"}) != item[2] for item in intro_d._outcome_notices)
    assert intro_d.take_notice("k-theo") == ""


@sync
async def test_calls6_3_call_between_two_uses_lowest_of_caller_and_both_people(tmp_path: Path) -> None:
    """Item 3: in a call, a voice between two people uses nobody's account/memory with the lowest rights of
    the caller and both people (never below that). At room microphones all stays as it is."""
    kael_v = at_deg(0, (0, 1))
    rina_v = at_deg(15, (0, 1))
    mid_v = at_deg(7.5, (0, 1))
    emb = make_embed({0: mid_v})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v], channel=VoiceChannel.CALL)
    store.enroll("rina", Role.ADULT, [rina_v, rina_v], channel=VoiceChannel.CALL)
    store.enroll("sam", Role.TEEN, [rina_v, rina_v], channel=VoiceChannel.CALL)
    store.enroll("maya", Role.CHILD, [rina_v, rina_v], channel=VoiceChannel.CALL)
    store.save(path)

    people = People(
        path, "campplus",
        {"kael": "k-kael", "rina": "k-rina", "sam": "k-sam", "maya": "k-maya"},
        "k-someone", 0.4, 0.05, 180.0, children=("maya",),
    )

    class StubBetween:
        accepts_defer = True
        certain = False

        def __init__(self, between: tuple[str, ...]) -> None:
            self.known_by = KnownBy("none", "between_two", between=between)
            self.meeting_restricted = False

        async def pick(self, _pcm: bytes, **_kw: Any) -> str:
            return "k-someone"

    cases = [
        # (between, caller, exp_ceiling)
        (("kael", "rina"), Speaker("k-kael", Tier.ADULT), Tier.ADULT),
        (("kael", "rina"), Speaker("k-kael", Tier.TEEN), Tier.TEEN),
        (("kael", "rina"), Speaker("k-kael", Tier.RESTRICTED), Tier.RESTRICTED),
        (("kael", "sam"), Speaker("k-kael", Tier.ADULT), Tier.TEEN),
        (("kael", "maya"), Speaker("k-kael", Tier.ADULT), Tier.RESTRICTED),
        (("kael", "rina"), None, Tier.RESTRICTED),
        ((), Speaker("k-kael", Tier.ADULT), Tier.RESTRICTED),
    ]
    for between, caller, exp_ceil in cases:
        call_p = CallAccountPicker(StubBetween(between), people, unknown_ceiling=Tier.RESTRICTED)
        acc = await call_p.pick(b"", default_speaker=caller)
        assert (acc, call_p.ceiling) == ("k-someone", exp_ceil), (between, caller)

    # Room microphone stays RESTRICTED when unknown_ceiling is RESTRICTED.
    cp = CeilingPicker(StubBetween(("kael", "rina")), people, private=False, unknown_ceiling=Tier.RESTRICTED,
                       turn_source=lambda: TurnSource.WAKE)
    assert await cp.pick(b"") == "k-someone"
    assert cp.ceiling == Tier.RESTRICTED

    # End-to-end with real Introductions in a call: nobody's account, adult rights preserved for two adults.
    store2 = ProfileStore()
    store2.enroll("kael", Role.ADULT, [kael_v, kael_v], channel=VoiceChannel.CALL)
    store2.enroll("rina", Role.ADULT, [rina_v, rina_v], channel=VoiceChannel.CALL)
    path2 = tmp_path / "voices2.npz"
    store2.save(path2)
    people2 = People(path2, "campplus", {"kael": "k-kael", "rina": "k-rina"}, "k-someone", 0.4, 0.05, 180.0)
    intro, brain = _make_intro(path2, emb, people2.accounts, {}, channel=VoiceChannel.CALL)
    call_p2 = CallAccountPicker(intro, people2, unknown_ceiling=Tier.RESTRICTED)
    picked = await call_p2.pick(sound(0, 4.0), text="Turn off the oven.", default_speaker=Speaker("k-kael", Tier.ADULT))
    assert picked == "k-someone" and call_p2.ceiling == Tier.ADULT
    await intro.reply("Turn off the oven.", [], _access(picked, "adult"))
    assert brain.people[-1] == "k-someone"


@sync
async def test_calls6_4_weak_introducer_confirm_explains_and_ends(tmp_path: Path) -> None:
    """Item 4: introducer recognized below KNOWN_WELL confirming 'the same person' hears why once and the
    introduction ends right there (no 'I need to hear a little more')."""
    now = [100.0]
    intro, path, _ = await _start_cut_mismatch_meeting(tmp_path, clock=lambda: now[0])
    acc = await intro.pick(sound(1, 4.0), "Yes, it's the same person.")
    assert acc == "k-someone"
    reply = await intro.reply("Yes, it's the same person.", [], _access("k-someone", "unknown"))
    assert reply == "I'm not sure enough that it's you, Kael, so I left Theo's voice as it was. You can try again later."
    assert "I need to hear a little more" not in reply
    assert intro._meeting is None
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)
    # Subsequent strong yes does not save anything because the introduction already ended.
    assert await intro.pick(sound(0, 4.0), "Yes, it's the same person.") == "k-kael"
    await intro.reply("Yes, it's the same person.", [], _access("k-kael"))
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)


@sync
async def test_calls6_5_game_timeout_addresses_introducer_while_confirming(tmp_path: Path) -> None:
    """Item 5: while the cross-channel confirmation is open, game_timeout addresses the introducer, not the newcomer."""
    now = [100.0]
    intro, _path, _ = await _start_cut_mismatch_meeting(tmp_path, clock=lambda: now[0])
    expected_q = "Theo sounds different from the Theo I know from a call. Is it the same person?"
    first = await intro.game_timeout("k-kael")
    assert first == f"Kael, are you there? {expected_q}"
    assert "Theo, are you there?" not in first
    for _ in range(MOST_SILENCES - 2):
        again = await intro.game_timeout("k-kael")
        assert again.startswith("Kael, are you there?")
    final = await intro.game_timeout("k-kael")
    assert final == "I'll wait. When you're ready, Kael, wake me and we'll go on."
    assert await intro.game_timeout("k-kael") == ""


@sync
async def test_calls6_6_confirm_same_person_requires_certain_and_forbids_newcomer(tmp_path: Path) -> None:
    """Item 6: confirmation needs ``certain``, and the newcomer cannot confirm it themselves (neither as an enrolled
    adult different from the introducer nor via self-confirmation even if introducer == name)."""
    kael_v = at_deg(0, (2, 3))
    theo_call = at_deg(0, (0, 1))
    theo_home = at_deg(0, (4, 5))
    emb = make_embed({0: kael_v, 1: theo_call, 2: theo_home})

    path = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v], channel=VoiceChannel.HOUSE)
    store.enroll("theo", Role.ADULT, [theo_call, theo_call], channel=VoiceChannel.CALL)
    store.save(path)

    intro, _ = _make_intro(path, emb, {"kael": "k-kael"}, {"theo": "k-theo"}, channel=VoiceChannel.HOUSE)
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], _access("k-kael"))
    await intro.pick(sound(2, 4.0), YES)
    await intro.reply(YES, [], _access("k-someone"))
    for _ in range(5):
        await intro.pick(sound(2, 8.0), "A story.")
        r = await intro.reply("A story.", [], _access("k-someone"))
        if "same person" in r:
            break
    assert intro._meeting is not None and intro._meeting.awaiting_same_person is True

    # Rule A: confirmation needs `certain` even when voice == introducer, adult, and known_by.how == "voice".
    async def uncertain_kael(_pcm: bytes, *, defer: bool = False, fresh: bool = False) -> str:
        intro._voices.certain = False
        intro._voices.score = 0.9
        intro._voices.known_by = KnownBy("voice", "", "kael", ("kael",))
        return "k-kael"

    real_pick = intro._voices.pick
    intro._voices.pick = uncertain_kael  # type: ignore[method-assign]
    assert await intro.pick(sound(0, 4.0), "Yes, it's the same person.") == "k-someone"
    out_uncertain = await intro.reply("Yes, it's the same person.", [], _access("k-someone", "unknown"))
    assert "need Kael to confirm" in out_uncertain
    assert intro._meeting is not None and intro._meeting.awaiting_same_person is True
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)

    # Also directly exercise _confirm_same_person with voice=kael and intro.certain=False.
    intro._voices.certain = False
    intro._meeting.missed = 0
    out_direct = await intro._confirm_same_person(intro._meeting, "Yes, it's the same person.", "kael")
    assert out_direct is not None and "need Kael to confirm" in out_direct
    assert intro._meeting is not None and intro._meeting.awaiting_same_person is True
    assert not ProfileStore.load(path).has_print_on("theo", VoiceChannel.HOUSE)
    intro._voices.pick = real_pick  # type: ignore[method-assign]

    # Rule B1: newcomer who is an enrolled adult on the other channel cannot confirm someone else's intro.
    store_b = ProfileStore()
    store_b.enroll("kael", Role.ADULT, [kael_v, kael_v], channel=VoiceChannel.HOUSE)
    store_b.enroll("theo", Role.ADULT, [theo_home, theo_home], channel=VoiceChannel.HOUSE)
    store_b.enroll("theo", Role.ADULT, [theo_call, theo_call], channel=VoiceChannel.CALL)
    path_b = tmp_path / "voices_b.npz"
    store_b.save(path_b)
    intro_b, _ = _make_intro(path_b, emb, {"kael": "k-kael", "theo": "k-theo"}, {}, channel=VoiceChannel.HOUSE)
    await intro_b.pick(sound(0, 4.0), "Meet Theo.")
    await intro_b.reply("Meet Theo.", [], _access("k-kael"))
    assert intro_b._meeting is not None
    intro_b._meeting.agreed = True
    intro_b._meeting.awaiting_same_person = True
    intro_b._meeting.other_channel = VoiceChannel.CALL
    intro_b._meeting.ask = "Theo sounds different from the Theo I know from a call. Is it the same person?"
    intro_b._meeting.clips = [np.frombuffer(sound(2, 8.0), "<i2").astype(np.float32) / 32768 for _ in range(4)]
    intro_b._voices.certain = True
    intro_b._voices.score = 0.9
    intro_b._voices.known_by = KnownBy("voice", "", "theo", ("theo",))
    out_newcomer = await intro_b._confirm_same_person(intro_b._meeting, "Yes, it's the same person.", "theo")
    assert out_newcomer is not None and "need Kael to confirm" in out_newcomer
    assert intro_b._meeting is not None and intro_b._meeting.awaiting_same_person is True

    # Rule B2: even if m.introducer == m.name, `voice != m.name` blocks self-confirmation.
    intro_b._meeting.introducer = "theo"
    intro_b._meeting.missed = 0
    out_self = await intro_b._confirm_same_person(intro_b._meeting, "Yes, it's the same person.", "theo")
    assert out_self is not None and "need Theo to confirm" in out_self
    assert intro_b._meeting is not None and intro_b._meeting.awaiting_same_person is True
