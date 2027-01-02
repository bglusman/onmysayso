"""Introductions together with the rights that a satellite gives to a turn: the voice library and the client library at once."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from onmysayso_voice.speakerid.introduce import EXPIRES_S, Introductions
from onmysayso_voice.speakerid.picker import KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, Role

_SPEC = importlib.util.spec_from_file_location("introduce_house", Path(__file__).resolve().parents[1] / "libs/onmysayso-voice/tests/test_introduce.py")
assert _SPEC and _SPEC.loader
_HOUSE = importlib.util.module_from_spec(_SPEC)  # the made-up voices and house of the library's own tests
sys.modules["introduce_house"] = _HOUSE
_SPEC.loader.exec_module(_HOUSE)
Access = _HOUSE.Access
Brain = _HOUSE.Brain
YES = _HOUSE.YES
_vec_embed = _HOUSE._vec_embed
sound = _HOUSE.sound
sync = _HOUSE.sync


@sync
async def test_p1_meeting_simple_rule_across_all_reviewer_sequences(tmp_path):
    """P1-1 + P2-6: from meeting open until over, only voice-alone >= KNOWN_WELL keeps a known account (open and private,
    before yes, during child intro, after yes, poor turn, even with unknown_ceiling=adult). Clear adults below KNOWN_WELL
    hear a short explanation without naming the adult."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile, TurnAccess
    from onmysayso_voice.transport.access import access_for
    from onmysayso_voice.speakerid.policy import Tier, _unit

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_yes = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    like_55 = _unit(np.array([0.55, 0.0, 0.835, 0.0, 0.0, 0.0, 0.0, 0.0]))
    poor_after_yes = _unit(np.array([0.50, 0.24, 0.832, 0.0, 0.0, 0.0, 0.0, 0.0]))
    adult_60 = _unit(np.array([0.60, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]))
    adult_65 = _unit(np.array([0.651, 0.0, np.sqrt(1.0 - 0.651**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: theo_yes, 2: like_55, 3: poor_after_yes, 4: adult_60, 5: adult_65})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo", "junior": "k-junior"}, children=("junior",))
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=people.children, clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str) -> tuple[str, Tier, str]:
        acc = await cp.pick(sound(idx, 4.0), text=text)
        assert cp.ceiling is not None
        access = TurnAccess(
            access_for(cp.ceiling, None).profile, access_for(cp.ceiling, None).caps,
            DeviceProfile.SHARED, "voice_lower", acc,
        )
        out = await intro.reply(text, [], access)
        return acc, cp.ceiling, out

    # Open meeting for adult newcomer Theo.
    await turn(0, "Meet Theo.")
    # 1. Before yes, open question at 0.55 vs Kael -> unknown account and rights (even with unknown_ceiling=adult).
    acc, ceil, _ = await turn(2, "What is on my calendar?")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
        "k-someone", Tier.RESTRICTED, "k-someone", "unknown", PROFILES["unknown"],
    )
    # 2. Before yes, private phrase at 0.55 vs Kael -> unknown account and rights.
    acc, ceil, _ = await turn(2, "Off the record, read my notes.")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
        "k-someone", Tier.RESTRICTED, "k-someone", "unknown", PROFILES["unknown"],
    )
    # 3. After Theo's yes, one poor turn (0.24 vs own, 0.50 vs Kael) -> unknown (open and private).
    assert "Thank you" in (await turn(1, YES))[2]
    for line in ("What is on my calendar?", "Off the record, read my notes."):
        before_n = len(brain.people)
        acc, ceil, _ = await turn(3, line)
        assert acc == "k-someone" and ceil == Tier.RESTRICTED
        if len(brain.people) > before_n:
            assert (brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
                "k-someone", "unknown", PROFILES["unknown"],
            )
    # 4. Clear adult below KNOWN_WELL (0.60) loses rights and queues one short explanation (without naming Kael).
    acc, ceil, out = await turn(4, "Turn off the oven.")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile) == ("k-someone", Tier.RESTRICTED, "k-someone", "unknown")
    note = intro.take_notice("k-someone")
    assert out == "from the core" and "guest" in note.lower() and "kael" not in note.lower()
    # 5. Clear adult at KNOWN_WELL (0.65) keeps adult account and rights with no explanation.
    acc, ceil, out = await turn(5, "Turn off the oven.")
    assert (acc, ceil, brain.people[-1]) == ("k-kael", Tier.ADULT, "k-kael")
    assert out == "from the core" and Cap.MEMORY_READ in brain.access[-1].caps
    # 6. Child introduction, after adult's yes (no sample kept): child at 0.55 vs Kael never gets Kael's account.
    await turn(0, "Stop.")
    await turn(0, "Meet Junior.")
    await turn(0, "Yes, you can learn Junior's voice.")
    before_calls = len(brain.people)
    acc, ceil, _ = await turn(2, "I played with my dog today.")
    assert acc == "k-someone" and ceil == Tier.RESTRICTED
    if len(brain.people) > before_calls:
        assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"


@sync
async def test_p1_meeting_blocks_held_rest_and_listening_mode_in_voice_core(tmp_path):
    """P1-1: VoiceCore checks the picker before held rest ('go on') and listening-mode changes."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import ALL
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    like_55 = _unit(np.array([0.55, 0.0, 0.835, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: like_55})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)

    class ModeBrain(Brain):
        want_mode: str | None = None

        def take_listening_mode(self, _identity: str) -> str | None:
            m, self.want_mode = self.want_mode, None
            return m

    brain = ModeBrain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("go on", "keep listening"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp)
    core._speakers = {"k-kael": Speaker("k-kael", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}
    await intro.pick(sound(0, 4.0), "Meet Theo.")
    await intro.reply("Meet Theo.", [], Access("k-kael"))
    # Seed a held adult reply for Kael; newcomer at 0.55 saying "go on" must NOT hear it.
    import time
    core._rest["k-kael"] = ("Secret adult continuation.", time.monotonic() + 60.0, False, ALL, True, False)
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="go on")
    assert all("Secret adult continuation." not in s for s in tts.said)
    assert "k-kael" in core._rest
    # Even if brain requests a listening mode change, VoiceCore refuses because who.ceiling is RESTRICTED.
    mode_before = core._gate.mode
    brain.want_mode = "always" if mode_before != "always" else "wake"
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="keep listening")
    assert core._gate.mode == mode_before


@sync
async def test_p2_outside_meeting_between_adults_keeps_unknown_ceiling(tmp_path):
    """P2-3: outside a meeting, two alike adults get the household's unknown_ceiling (adult/teen/restricted), never less."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import DeviceProfile, TurnAccess
    from onmysayso_voice.transport.access import access_for
    from onmysayso_voice.speakerid.policy import Tier, _unit

    kael_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex_v = _unit(np.array([0.90, 0.436, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    mid = _unit(np.array([0.97, 0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: mid})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("alex", Role.ADULT, [alex_v, alex_v])
    path = tmp_path / "voices.npz"
    store.save(path)

    for unknown_ceiling, expected_profile in (
        (Tier.ADULT, "adult"),
        (Tier.TEEN, "teen"),
        (Tier.RESTRICTED, "unknown"),
    ):
        brain = Brain()
        people = People(path, "campplus", {"kael": "k-kael", "alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0)
        intro = Introductions(
            brain, emb, path, people.accounts, {}, people.unknown,
            lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
            clock=lambda: 0.0,
        )
        cp = CeilingPicker(intro, people, private=False, unknown_ceiling=unknown_ceiling, turn_source=lambda: TurnSource.WAKE)
        acc = await cp.pick(sound(0, 4.0), text="Turn off the oven.")
        assert acc == "k-someone" and cp.ceiling == unknown_ceiling
        base = access_for(cp.ceiling, None)
        access = TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc)
        await intro.reply("Turn off the oven.", [], access)
        assert brain.people[-1] == "k-someone"
        assert brain.access[-1].profile == expected_profile
        assert brain.access[-1].caps == base.caps


@sync
async def test_child_yes_by_introducer_below_known_well_succeeds_and_hint_still_fires(tmp_path):
    """Review alike5 #1: the adult who opened a child intro may give yes/no with their normal certain voice even when
    scoring below KNOWN_WELL (0.65). Core rights stay restricted, non-certain/session/too_short/ambiguous/stranger yes
    still hears 'I need to hear a little more', and another adult at 0.55 cannot say yes."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_55 = _unit(np.array([0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    alex_55 = _unit(np.array([0.0, 0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0, 0.0, 0.0, 0.0]))
    stranger = _unit(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: alex, 2: kael_55, 3: alex_55, 4: stranger})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    store.enroll("alex", Role.ADULT, [alex, alex])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael", "alex": "k-alex"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"junior": "k-junior"}, children=("junior",))
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=people.children, clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str, dur: float = 4.0, *, defer: bool = False) -> tuple[str, Tier, str]:
        acc = await cp.pick(sound(idx, dur), text=text, defer=defer)
        if defer:
            cp.commit_pick()
        assert cp.ceiling is not None
        base = access_for(cp.ceiling, None)
        access = TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc)
        return acc, cp.ceiling, await intro.reply(text, [], access)

    # Kael opens child intro cleanly.
    acc, ceil, out = await turn(0, "Meet Junior.")
    assert (acc, ceil) == ("k-kael", Tier.ADULT) and "Hi Junior!" in out

    # Non-certain voice (too short) saying yes -> hint still fires, not agreed.
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.", dur=0.5)
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and intro._meeting is not None and not intro._meeting.agreed

    # Unknown stranger saying yes -> hint still fires, not agreed.
    acc, ceil, out = await turn(4, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and not intro._meeting.agreed

    # Session (not certain) match for Kael saying yes -> hint still fires.
    intro._meeting.missed = 0
    real_voices_pick = intro._voices.pick

    async def session_pick(pcm, *, defer=False, fresh=False):
        intro._voices.certain = False
        intro._voices.score = -1.0
        intro._voices.known_by = KnownBy("session", "", "kael", ("kael",))
        return "k-kael"

    intro._voices.pick = session_pick
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and not intro._meeting.agreed

    # Ambiguous pair saying yes -> hint still fires.
    intro._meeting.missed = 0
    async def ambiguous_pick(pcm, *, defer=False, fresh=False):
        intro._voices.certain = True
        intro._voices.score = 0.55
        intro._voices.known_by = KnownBy("voice", "between_two", "", ("kael", "alex"), between=("kael", "alex"))
        return "k-kael"

    intro._voices.pick = ambiguous_pick
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert out.startswith("I need to hear a little more") and not intro._meeting.agreed
    intro._voices.pick = real_voices_pick

    # Another adult (Alex) at 0.55 cannot say yes for Junior.
    intro._meeting.missed = 0
    acc, ceil, out = await turn(3, "Yes, you can learn Junior's voice.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert not intro._meeting.agreed and "Kael," in out

    # Kael at 0.55 asking a core question still goes to the core as unknown/guest with restricted rights.
    intro._meeting.missed = 0
    acc, ceil, out = await turn(2, "Turn off the oven.")
    assert (acc, ceil, brain.people[-1], brain.access[-1].profile, brain.access[-1].caps) == (
        "k-someone", Tier.RESTRICTED, "k-someone", "unknown", PROFILES["unknown"],
    )
    assert out == "from the core" and "guest" in intro.take_notice("k-someone").lower()

    # Kael at 0.55 (normal certain voice, < KNOWN_WELL) saying yes IS accepted (including with defer=True)!
    intro._meeting.missed = 0
    acc, ceil, out = await turn(2, "Yes, you can learn Junior's voice.", defer=True)
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert intro._meeting.agreed is True and out.startswith("Thank you!")
    assert intro.take_notice("k-someone") == ""

    # Another certain adult (Alex) at 0.55 saying no still declines the child intro.
    await turn(0, "Stop.")
    await turn(0, "Meet Junior.")
    acc, ceil, out = await turn(3, "No.")
    assert (acc, ceil) == ("k-someone", Tier.RESTRICTED)
    assert intro._meeting is None and "won't learn Junior's voice" in out


@sync
async def test_newcomer_resembling_adult_near_tie_stays_in_interview_and_counts(tmp_path):
    """Review alike5 #2: during an interview, a newcomer answer that resembles a known adult (score >= threshold,
    < KNOWN_WELL -> lowered_adult=True, near_tie=True) never goes to the core, counts toward MOST_TURNS, and closes
    cleanly without saving."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.introduce import MOST_TURNS
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_yes = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    # Like kael 0.58 (>= threshold 0.4, < KNOWN_WELL 0.65 -> lowered_adult=True) and like theo_yes 0.55 (near_tie: 0.55 >= 0.58 - 0.05).
    theo_near = _unit(np.array([0.58, 0.55, np.sqrt(1.0 - 0.58**2 - 0.55**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    # Clearly kael below KNOWN_WELL (0.58 vs kael, 0.05 vs theo_yes -> NOT near_tie).
    kael_remark = _unit(np.array([0.58, 0.05, np.sqrt(1.0 - 0.58**2 - 0.05**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: theo_yes, 2: theo_near, 3: kael_remark})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str) -> str:
        acc = await cp.pick(sound(idx, 4.0), text=text)
        assert cp.ceiling is not None
        base = access_for(cp.ceiling, None)
        return await intro.reply(text, [], TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc))

    await turn(0, "Meet Theo.")
    assert "Thank you!" in await turn(1, YES)
    assert len(brain.asked) == 0

    # A clear adult remark below KNOWN_WELL (NOT near_tie) still goes to the core as guest with notice.
    out = await turn(3, "Turn off the oven.")
    assert out == "from the core" and brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert "guest" in intro.take_notice("k-someone").lower()
    calls_before = len(brain.asked)

    # Now Theo's answers resemble Kael (near_tie + lowered_adult): none go to core, every one counts.
    for turn_no in range(1, MOST_TURNS):
        out = await turn(2, "I went for a long walk in the park today.")
        assert len(brain.asked) == calls_before, f"answer {turn_no} leaked to core"
        assert "i couldn't tell you and kael apart just then." in out.lower()
        assert "theo, please tell me again:" in out.lower()
        assert intro._meeting is not None and intro._meeting.turns == turn_no
    final = await turn(2, "I also cooked dinner for everyone.")
    assert len(brain.asked) == calls_before
    assert "can't tell theo apart from kael" in final.lower() and "saved nothing" in final.lower()
    assert intro._meeting is None and "theo" not in ProfileStore.load(path).roles


@pytest.mark.parametrize("stream_first", [True, False])
@sync
async def test_meeting_lowered_adult_note_spoken_once_after_reply_early_speech_on_and_off(tmp_path, stream_first):
    """Review alike5 #3: with early speech on AND off, a lowered-adult guest reply is never repeated, and the
    guest explanation is spoken exactly once, strictly AFTER the reply."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    adult_60 = _unit(np.array([0.60, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: adult_60})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)

    class StreamBrain(Brain):
        accepts_stream = True

        async def reply(self, text, history, access, on_delta=None, **kw):
            self.asked.append(text)
            self.access.append(access)
            self.people.append(access.person)
            if text == "silent":
                return ""
            first, second = "First sentence here.", "Second sentence follows."
            if on_delta is not None:
                on_delta(first + " ")
                on_delta(second)
            return f"{first} {second}"

    brain = StreamBrain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("meet", "ask", "silent"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp,
                     reply_target_words=40, stream_first_sentence=stream_first)
    core._speakers = {"k-kael": Speaker("k-kael", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}

    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="Meet Theo.")
    tts.said.clear()

    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="Turn off the oven.")
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert intro._pending_notice is None
    joined = " ".join(tts.said)
    assert joined.count("First sentence here.") == 1, f"reply repeated: {tts.said}"
    assert joined.count("Second sentence follows.") == 1, f"reply repeated: {tts.said}"
    note = "i wasn't sure who said that, so i answered the way i would for a guest."
    assert joined.lower().count(note) == 1, f"note not spoken once: {tts.said}"
    assert joined.lower().index(note) > joined.index("Second sentence follows."), f"note spoken before reply: {tts.said}"
    assert "Second sentence follows. While" in tts.said[-1], "one utterance: after a second one a speaker would not listen"
    assert "kael" not in joined.lower()

    # Empty core reply still speaks the guest explanation once.
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="silent")
    assert len(tts.said) == 1 and "i wasn't sure who said that, so i answered the way i would for a guest." in tts.said[0].lower()


@sync
async def test_demo_noisy_room_stranger_introduction_line_by_line(tmp_path):
    """Demo scene: a stranger is introduced by an adult in a noisy room — check what is SAID at every single line:
    introduction, newcomer's question before yes, yes, three answers, adult's noisy remark in between, saved voice,
    and newcomer's first real request."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_noisy = _unit(np.array([0.58, 0.0, np.sqrt(1.0 - 0.58**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo = _unit(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    theo_noisy = _unit(np.array([0.05, 0.90, 0.0, np.sqrt(1.0 - 0.05**2 - 0.90**2), 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: kael_noisy, 2: theo, 3: theo_noisy})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)

    class DemoBrain(Brain):
        accepts_stream = True

        async def reply(self, text, history, access, on_delta=None, **kw):
            self.asked.append(text)
            self.access.append(access)
            self.people.append(access.person)
            if text == "What time is it?":
                ans = "It is ten o'clock."
            elif text == "Turn off the oven.":
                ans = "I cannot do that as a guest."
            elif text == "What is on my calendar?":
                ans = "You have dinner at seven."
            else:
                raise AssertionError(f"unexpected core request: {text!r}")
            if on_delta is not None:
                on_delta(ans)
            return ans

    brain = DemoBrain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("unused"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp,
                     reply_target_words=40, stream_first_sentence=True)
    core._speakers = {
        "k-kael": Speaker("k-kael", Tier.ADULT),
        "k-theo": Speaker("k-theo", Tier.ADULT),
        "k-someone": Speaker("k-someone", Tier.RESTRICTED),
    }

    async def say_line(idx: int, text: str, dur: float = 4.0) -> list[str]:
        tts.said.clear()
        await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(idx, dur), text=text)
        return list(tts.said)

    from onmysayso_voice.speakerid.introduce import QUESTIONS

    # 1. Adult introduces stranger.
    said = await say_line(0, "Meet Theo.")
    assert said == ["Hi Theo, nice to meet you! If I may learn your voice, please say: yes, you can learn my voice."]

    # 2. Newcomer asks a question before consenting: answered as guest, open question re-asked to Theo.
    said = await say_line(3, "What time is it?")
    assert said == ["It is ten o'clock. Theo, if I may learn your voice, please say: yes, you can learn my voice."]
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"
    assert intro._meeting is not None and not intro._meeting.agreed

    # 3. Newcomer agrees.
    said = await say_line(2, "Yes, you can learn my voice.")
    assert said == [f"Thank you! I'll ask a few questions so I can hear you talk. {QUESTIONS[0]}"]
    assert intro._meeting.agreed is True

    # 4. Answer 1 (noisy, 10 s: 4 s yes + 10 s = 14 s < halfway 15 s).
    said = await say_line(3, "I walked by the river and saw two herons this morning.", dur=10.0)
    assert said == [f"Thank you. {QUESTIONS[1]}"]

    # 5. Adult remark in between (noisy, score 0.58 < KNOWN_WELL): answered as guest, note then re-ask to Theo.
    said = await say_line(1, "Turn off the oven.")
    assert said == [
        (
            "I cannot do that as a guest. "
            "While I'm learning a new voice, I wasn't sure who said that, so I answered the way I would for a guest. "
            f"Theo, {QUESTIONS[1][0].lower()}{QUESTIONS[1][1:]}"
        ),
    ]
    assert brain.people[-1] == "k-someone" and brain.access[-1].profile == "unknown"

    # 6. Answer 2 (noisy, crosses halfway: 24 s >= 15 s).
    said = await say_line(3, "I really love vegetable soup with crusty bread and garlic.", dur=10.0)
    assert said == [f"Thanks, we're more than halfway. {QUESTIONS[2]}"]

    # 7. Answer 3 (noisy, enough speech: 34 s >= 30 s -> asks Kael to confirm before saving).
    said = await say_line(3, "Last summer I visited the mountains and hiked every day.", dur=10.0)
    assert said == ["I'm about to remember this voice as Theo. Kael, was that Theo speaking?"]
    assert intro._meeting is not None and "theo" not in ProfileStore.load(path).roles

    # 7b. Kael confirms in his certain voice -> voice saved!
    said = await say_line(0, "Yes.")
    assert said == ["Thank you, Theo! I know your voice now. You can ask me anything you like."]
    assert intro._meeting is None and "theo" in ProfileStore.load(path).roles

    # 8. Newcomer's first real request: recognized as Theo with adult rights, no guest note.
    said = await say_line(2, "What is on my calendar?")
    assert said == ["You have dinner at seven."]
    assert brain.people[-1] == "k-theo" and brain.access[-1].profile == "adult"


@pytest.mark.parametrize("stream_first", [True, False])
@sync
async def test_guest_note_dropped_when_cut_and_notice_waits_after_question_reply(tmp_path, stream_first):
    """Point 2: guest notes are dropped when cut off (only 'I stopped / I saved nothing' notices persist),
    and a reply ending in a question keeps its question last while the notice waits for the next reply."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.introduce import _MEETING_ADULT_NOTE
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.core import Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    kael_noisy = _unit(np.array([0.58, 0.0, np.sqrt(1.0 - 0.58**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: kael_noisy})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    now = [0.0]

    class QBrain(Brain):
        accepts_stream = True

        async def reply(self, text, history, access, on_delta=None, **kw):
            if text == "ask question":
                ans = "I checked your list. Which day would you like?"
            elif text == "plain":
                ans = "Okay, done."
            else:
                ans = "It is ten o'clock."
            if on_delta is not None:
                on_delta(ans)
            return ans

    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"theo": "k-theo"})
    intro = Introductions(
        QBrain(), emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: now[0],
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)
    tts = StubSynthesizer()
    t = FakeTransport()
    core = VoiceCore(transcriber=StubTranscriber("unused"), synthesizer=tts,
                     brain=intro, guard_s=0, game_timeout_s=0, person_picker=cp,
                     reply_target_words=40, stream_first_sentence=stream_first)
    core._speakers = {"k-kael": Speaker("k-kael", Tier.ADULT), "k-someone": Speaker("k-someone", Tier.RESTRICTED)}

    orig_speak = core._speak
    cut_notice = [False]

    async def maybe_cut(transport, text, **kw):
        if cut_notice[0] and ("guest" in text.lower() or "ran out of time" in text.lower()):
            cut_notice[0] = False
            return False
        return await orig_speak(transport, text, **kw)

    core._speak = maybe_cut

    # 1. Guest note cut off -> dropped (not restored for next turn).
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="Meet Theo.")
    cut_notice[0] = True
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(1, 4.0), text="What time is it?")
    assert intro._guest_notice is None and intro._pending_notice is None and intro._reask_notice is None
    assert intro.take_notice("k-someone") == ""

    # 2. Direct restore_notice with guest note is dropped; persistent notice is kept.
    intro.restore_notice("k-someone", _MEETING_ADULT_NOTE)
    assert intro._pending_notice is None
    stopped_msg = "I stopped trying to learn Theo's voice because we ran out of time, so I saved nothing. Say meet Theo whenever you want to try again."
    intro.restore_notice("k-someone", stopped_msg)
    assert intro._pending_notice == stopped_msg
    assert intro.take_notice("k-someone") == stopped_msg

    # 3. Combined persistent + guest note cut off -> only persistent part is kept.
    intro._pending_notice = stopped_msg
    intro._guest_notice = _MEETING_ADULT_NOTE
    combined = intro.take_notice("k-someone")
    assert stopped_msg in combined and _MEETING_ADULT_NOTE in combined
    intro.restore_notice("k-someone", combined)
    assert intro._pending_notice == stopped_msg
    assert "guest" not in intro._pending_notice.lower()
    intro.take_notice("k-someone")

    # 4. Reply ending in a question keeps the question last; persistent notice waits for next reply.
    now[0] += EXPIRES_S + 1
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="ask question")
    assert " ".join(tts.said) == "I checked your list. Which day would you like?"
    assert tts.said[-1].endswith("Which day would you like?")
    assert intro._pending_notice is not None and "ran out of time" in intro._pending_notice
    tts.said.clear()
    await core._turn(t, Speaker("k-kael", Tier.ADULT), sound(0, 4.0), text="plain")
    assert len(tts.said) == 1 and tts.said[0].startswith("Okay, done. I stopped") and "ran out of time" in tts.said[0]
    assert intro._pending_notice is None


@sync
async def test_child_resembling_adult_first_answers_count_and_stay_out_of_core(tmp_path):
    """Point 3: after an adult's yes for a child, a child whose voice resembles a known adult has their
    first answers counted without going to the core or saving the adult's voice."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.introduce import MOST_TURNS
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    child_like_kael = _unit(np.array([0.55, 0.0, np.sqrt(1.0 - 0.55**2), 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: kael, 1: child_like_kael})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael, kael])
    path = tmp_path / "voices.npz"
    store.save(path)
    brain = Brain()
    people = People(path, "campplus", {"kael": "k-kael"}, "k-someone", 0.4, 0.05, 180.0,
                    newcomers={"junior": "k-junior"}, children=("junior",))
    intro = Introductions(
        brain, emb, path, people.accounts, people.newcomers, people.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        children=people.children, clock=lambda: 0.0,
    )
    cp = CeilingPicker(intro, people, private=False, unknown_ceiling=Tier.ADULT, turn_source=lambda: TurnSource.WAKE)

    async def turn(idx: int, text: str) -> str:
        acc = await cp.pick(sound(idx, 4.0), text=text)
        assert cp.ceiling is not None
        base = access_for(cp.ceiling, None)
        return await intro.reply(text, [], TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc))

    await turn(0, "Meet Junior.")
    # Interruption before child consent re-asks the introducer, not "Junior, Kael, ...".
    assert await turn(0, "What time is it?") == "from the core"
    assert intro.take_notice("k-someone") == "Kael, if I may learn Junior's voice, please say: yes, you can learn Junior's voice."

    assert "Thank you!" in await turn(0, "Yes, you can learn Junior's voice.")
    calls_before = len(brain.asked)
    for turn_no in range(1, MOST_TURNS):
        out = await turn(1, "I played with my dog today.")
        assert len(brain.asked) == calls_before, f"child answer {turn_no} leaked to core"
        assert intro._meeting is not None and intro._meeting.turns == turn_no
        assert intro._meeting.clips == []
        assert out.startswith("I think that was somebody else. Junior, ")
    final = await turn(1, "I like drawing rockets.")
    assert len(brain.asked) == calls_before
    assert "saved nothing" in final.lower()
    assert intro._meeting is None and "junior" not in ProfileStore.load(path).roles


@sync
async def test_adult_and_teen_pair_capped_to_teen(tmp_path):
    """Point 4b: an ambiguous adult + teen pair is capped to teen (never adult), and stays unknown under restricted ceiling."""
    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People
    from onmysayso_voice.speakerid.access import PROFILES, DeviceProfile, TurnAccess
    from onmysayso_voice.speakerid.policy import Tier, _unit
    from onmysayso_voice.transport.access import access_for

    kael_v = _unit(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    teen_v = _unit(np.array([0.90, 0.436, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    mid = _unit(np.array([0.97, 0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    emb = _vec_embed({0: mid})
    store = ProfileStore()
    store.enroll("kael", Role.ADULT, [kael_v, kael_v])
    store.enroll("teen", Role.TEEN, [teen_v, teen_v])
    path = tmp_path / "voices.npz"
    store.save(path)

    for unknown_ceiling, expected_profile in ((Tier.ADULT, "teen"), (Tier.RESTRICTED, "unknown")):
        brain = Brain()
        people = People(path, "campplus", {"kael": "k-kael", "teen": "k-teen"}, "k-someone", 0.4, 0.05, 180.0)
        intro = Introductions(
            brain, emb, path, people.accounts, {}, people.unknown,
            lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
            clock=lambda: 0.0,
        )
        cp = CeilingPicker(intro, people, private=False, unknown_ceiling=unknown_ceiling, turn_source=lambda: TurnSource.WAKE)
        acc = await cp.pick(sound(0, 4.0), text="Turn off the oven.")
        assert acc == "k-someone" and cp.ceiling == (Tier.TEEN if unknown_ceiling is Tier.ADULT else Tier.RESTRICTED)
        base = access_for(cp.ceiling, None)
        await intro.reply("Turn off the oven.", [], TurnAccess(base.profile, base.caps, DeviceProfile.SHARED, "voice_lower", acc))
        assert brain.people[-1] == "k-someone"
        assert brain.access[-1].profile == expected_profile
        assert brain.access[-1].caps == PROFILES[expected_profile]

    # Direct _pair_access check: even if caller passed adult access, adult + teen pair lowers to teen.
    brain2 = Brain()
    people2 = People(path, "campplus", {"kael": "k-kael", "teen": "k-teen"}, "k-someone", 0.4, 0.05, 180.0)
    intro2 = Introductions(
        brain2, emb, path, people2.accounts, {}, people2.unknown,
        lambda s, acc: VoicePicker(emb, s, acc, "k-someone", policy=Policy(threshold=0.4, margin=0.05)),
        clock=lambda: 0.0,
    )
    adult_access = TurnAccess("adult", PROFILES["adult"], DeviceProfile.SHARED, "voice_lower", "k-someone")
    await intro2.pick(sound(0, 4.0), text="Turn off the oven.")
    await intro2.reply("Turn off the oven.", [], adult_access)
    assert brain2.access[-1].profile == "teen" and brain2.access[-1].caps == PROFILES["teen"]

    # Asked-pair flow also executes the kept request at teen rights, never adult.
    ask = await intro2.reply("What is on my calendar?", [], adult_access)
    assert ask == "Is this Kael or Teen?"
    out = await intro2.reply("Kael.", [], adult_access)
    assert out == "Got it, Kael. from the core"
    assert brain2.access[-1].profile == "teen" and brain2.access[-1].caps == PROFILES["teen"]
