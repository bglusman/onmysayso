"""Several people at one device, told apart by voice (here: by how loud the noise is)."""

import asyncio
import json
import logging
import wave
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from core_fixture import CoreProcess, sha256_hex
from espfakes import ACCOUNT, Brain, FakeDevice, Stt, Tts, config, noise, until
from test_session import running

from onmysayso_client import people
from esphome_satellite.__main__ import check, main
from onmysayso_client.people import People
from onmysayso_client.hearing import CeilingPicker, Recorder, RecordingPicker, TurnSource
from esphome_satellite.session import Session
from esphome_satellite.transport import EspTransport, Phase
from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.picker import KnownBy, VoicePicker
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier, changing
from onmysayso_voice.transport import EnergyVad
from onmysayso_voice.transport.raw_audio import EVERYONE

ALEX, KID, SOMEONE = "kitchen-alex", "kitchen-kid", "kitchen-someone"
PEOPLE = {"people": {"profiles": "/nowhere/voices.npz", "unknown": SOMEONE, "accounts": {"alex": ALEX, "kid": KID}}}
SPEECH = noise(0.6)
TOKEN = "CANARY_ESPHOME_TOKEN_1234"


class Picker:
    certain = True

    def __init__(self, *accounts: str) -> None:
        self.accounts = list(accounts)

    async def pick(self, pcm: bytes) -> str:
        return self.accounts.pop(0)


async def test_the_voice_decides_whose_turn_it_is_whatever_the_wake_word():
    dev, brain = FakeDevice(), Brain()
    sections = PEOPLE | {"wake_words": {"okay_nabu": ACCOUNT, "hey_jarvis": KID}}
    async with running(dev, Stt("one", "two", "three"), brain=brain, picker=Picker(ALEX, KID, SOMEONE), **sections) as s:
        await dev.wake("Hey Jarvis")
        for n, who in enumerate((ALEX, KID, SOMEONE), 1):
            await dev.say(SPEECH)
            await until(lambda n=n: len(dev.heard) == n)
            assert brain.access[-1].person == who and s.transport.speaker.identity == who
            await until(lambda n=n: dev.runs == n + 1)  # it listens on, without a wake word, whoever spoke
        assert brain.asked == ["one", "two", "three"]


async def test_neither_the_button_nor_a_wake_word_says_who_it_is():
    dev = FakeDevice()
    async with running(dev, Stt(), picker=Picker(), **PEOPLE, wake_words={"okay_nabu": ACCOUNT, "hey_jarvis": KID}) as s:
        for word in (None, "Okay Nabu", "Hey Jarvis"):
            await dev.wake(word)
            assert s.transport.speaker.identity == SOMEONE
            await until(lambda: dev.state == "IDLE")


async def test_the_real_core_gives_each_voice_its_own_rights(tmp_path):
    core = CoreProcess(tmp_path)
    raw = json.loads(core.cfg_path.read_text())
    raw["devices"].append({"device_id": "kitchen-voice", "token_sha256": sha256_hex(TOKEN), "user": None, "ceiling": "unknown",
                           "gateway": True, "attested_accounts": {
                               ACCOUNT: {"person": "Alice", "ceiling": "adult"}, ALEX: {"person": "Alice", "ceiling": "adult"},
                               KID: {"person": "Kid", "ceiling": "child"}, SOMEONE: {"person": "Someone", "ceiling": "unknown"}}})
    core.cfg_path.write_text(json.dumps(raw))
    core.start()
    dev = FakeDevice()
    said = "turn on the office light"
    s = Session(config(core={"url": core.ws_url}, **PEOPLE), environ={"ESP_TOKEN": TOKEN}, stt=Stt(said, said, said), tts=Tts(),
                picker=Picker(KID, SOMEONE, ALEX), vad_factory=EnergyVad, make_client=dev.client, retry_s=0.05)
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.core_problem is None and s.transport.problem is None, 15)
        await dev.wake()
        for n, lights in enumerate((0, 0, 1), 1):
            await dev.say(noise(0.6))
            # The device listens again a moment before the core has noted that the reply was heard. Words said in that
            # moment count as said over it, and these repeat the reply: its echo, which is not answered.
            await until(lambda n=n: len(dev.heard) == n and dev.runs == n + 1 and not s.core.playing, 15)
            assert len(core.ha.requests) == lights
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
        core.stop()


@pytest.mark.parametrize("change, problem", [
    ({"unknown": ""}, "lowercase account"), ({"accounts": {}}, "accounts is required"),
    ({"model": "x"}, "model must be"), ({"profiles": ""}, "profiles is required")])
def test_problems_with_the_people_are_named(change, problem):
    with pytest.raises(ConfigError, match=problem):
        config(people=PEOPLE["people"] | change)


@pytest.mark.parametrize("kind", ["private", "shared"])
def test_an_unknown_voice_and_a_child_are_never_given_an_adults_ceiling(kind):
    cfg = config(room={"kind": kind}, people=PEOPLE["people"] | {"children": ["kid"]})
    ceilings = {s.identity: s.ceiling for s in cfg.speakers()}
    assert ceilings == {SOMEONE: Tier.RESTRICTED, ALEX: Tier.ADULT, KID: Tier.RESTRICTED}


def test_what_a_turn_may_do_follows_the_voice_and_the_role_it_has_now():
    cfg = config(people=PEOPLE["people"] | {"newcomers": {"robin": "kitchen-robin"}})
    assert cfg.ceiling("kitchen-robin", {}, recognized=True) == Tier.RESTRICTED
    assert cfg.ceiling("kitchen-robin", {"robin": Role.ADULT}, recognized=True) == Tier.ADULT
    assert cfg.ceiling(ALEX, {"alex": Role.CHILD}, recognized=True) == Tier.RESTRICTED
    assert cfg.ceiling(ALEX, {"alex": Role.ADULT}, recognized=False) == Tier.RESTRICTED


def test_an_unclear_voice_on_an_adults_own_account_is_not_the_adult():
    cfg = config(people=PEOPLE["people"] | {"unknown": ALEX})
    assert {s.identity: s.ceiling for s in cfg.speakers()}[ALEX] == Tier.RESTRICTED
    assert cfg.ceiling(ALEX, {}, recognized=False) == Tier.RESTRICTED and cfg.ceiling(ALEX, {}, recognized=True) == Tier.ADULT


def test_a_child_has_an_account_of_their_own():
    with pytest.raises(ConfigError, match="of their own"):
        config(people={"accounts": {"kid": ALEX, "alex": ALEX}, "unknown": SOMEONE, "children": ["kid"]})


async def test_each_turn_is_given_what_its_voice_and_its_role_allow(tmp_path):
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")})

    class Says:
        known_by, account = None, ALEX

        async def pick(self, pcm):
            return self.account

    says = Says()
    assert cfg.people is not None
    picker = CeilingPicker(says, cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           turn_source=lambda: TurnSource.WAKE)
    store = ProfileStore()
    for role, ceiling in ((Role.ADULT, Tier.ADULT), (Role.CHILD, Tier.RESTRICTED)):  # learnt again while it runs
        store.enroll("alex", role, [np.eye(8)[0]])
        store.save(tmp_path / "voices.npz")
        says.known_by = KnownBy("voice")
        assert await picker.pick(b"") == ALEX and picker.ceiling == ceiling
    says.known_by = KnownBy("none", "failed")
    await picker.pick(b"")
    assert picker.ceiling == Tier.RESTRICTED


def test_a_household_may_let_an_unclear_voice_do_more_and_says_so():
    cfg = config(people=PEOPLE["people"] | {"unknown_ceiling": "adult"})
    assert {s.identity: s.ceiling for s in cfg.speakers()}[SOMEONE] == Tier.ADULT and "is adult" in cfg.who_line()


def test_a_private_room_lists_all_its_accounts():
    cfg = config(**PEOPLE)
    assert [s.identity for s in cfg.speakers()] == [SOMEONE, ALEX, KID]  # and [room] account is nobody here
    assert SOMEONE in cfg.who_line() and "not a lock" in cfg.who_line() and "ONE OF THEM" not in cfg.who_line()
    assert "ONE OF THEM" in config(people=PEOPLE["people"] | {"unknown": ALEX}).who_line()  # a household may choose that, and sees it


def test_a_voice_is_learned_from_recordings_and_then_recognized(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.abs(np.fft.rfft(x[:16000]))[:8000].reshape(80, -1).sum(1))
    rate, files = 48000, {}
    for name, hz in (("alex", 200), ("kid", 3000)):
        files[name] = tmp_path / f"{name}.wav"
        sf.write(files[name], 0.3 * np.sin(2 * np.pi * hz * np.arange(rate * 4) / rate), rate)
    who = People(tmp_path / "v" / "voices.npz", "campplus", {"alex": ALEX, "kid": KID}, SOMEONE, 0.5, 0.05, 60.0)
    with pytest.raises(ConfigError, match="cannot read the voice profiles"):
        people.load_picker(who)
    assert "30 s or more" in people.learn_voice(who, "alex", "adult", [files["alex"]])
    with pytest.raises(ConfigError, match="no enrolled voice for: kid"):
        people.load_picker(who)
    people.learn_voice(who, "kid", "child", [files["kid"]])
    assert who.profiles.stat().st_mode & 0o777 == 0o600
    assert people.who(who, [files["kid"]])[0].startswith("kid.wav: kid 1.00")
    pcm = (people.read(files["alex"]) * 32767).astype("<i2").tobytes()
    assert asyncio.run(people.load_picker(who).pick(pcm)) == ALEX


def test_a_profiles_name_without_its_ending_is_the_file_that_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    sf.write(tmp_path / "a.wav", np.full(32000, 0.1), 16000)
    who = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices")}).people
    for name in ("alex", "kid"):
        people.learn_voice(who, name, "adult", [tmp_path / "a.wav"])
    assert [f.name for f in tmp_path.glob("voices*") if f.suffix != ".lock"] == ["voices.npz"] and who.profiles.stat().st_mode & 0o777 == 0o600
    assert set(ProfileStore.load(who.profiles).roles) == {"alex", "kid"}


def test_the_settings_reach_the_picker(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: x)
    store = ProfileStore()
    for name in ("alex", "kid"):
        store.enroll(name, Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "v.npz")
    picker = people.load_picker(config(people=PEOPLE["people"] | {
        "profiles": str(tmp_path / "v.npz"), "threshold": 0.7, "margin": 0.2, "keep_s": 9, "stay_threshold": 0.12, "judge_s": 3, "close_call_ends": True, "short_s": 2, "short_threshold": 0.35,
        "joined_threshold": 0.8, "joined_margin": 0.3}).people)
    picker = picker._picker
    assert (picker._policy.threshold, picker._policy.margin, picker._keep_s, picker._stay_threshold, picker._judge_s, picker._close_call_ends, picker._short_threshold) == (0.7, 0.2, 9, 0.12, 3, True, 0.35)
    assert (picker._joined.threshold, picker._joined.margin) == (0.8, 0.3)


def test_people_who_sound_alike_are_named_in_the_settings_and_reach_the_picker(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: x)
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.enroll("kid", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(tmp_path / "v.npz")

    def at(**more):
        return config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz"), **more})

    assert at().people.sounds_alike == () and people.load_picker(at().people)._picker._sounds_alike == ()
    named = at(sounds_alike=[["alex", "kid"]])
    assert people.load_picker(named.people)._picker._sounds_alike == ({"alex", "kid"},)
    assert "Known to sound alike: alex and kid." in named.who_line() and "sound alike" not in at().who_line()


@pytest.mark.parametrize("wrong", ["alex", ["alex", "kid"], [["alex"]], [["alex", "alex"]], [["alex", "nobody"]], [["alex", 3]], [[["alex"], "kid"]]])
def test_a_mistake_in_who_sounds_alike_is_said(wrong):
    with pytest.raises(ConfigError, match="sounds_alike must be a list of groups"):
        config(people=PEOPLE["people"] | {"sounds_alike": wrong})


@pytest.mark.parametrize("theirs", [ALEX, KID])
def test_who_sounds_alike_is_refused_when_unknown_voices_count_as_somebody(theirs):
    """Else a turn of one that is not clear would be on the other's account, or a third one's, with their history."""
    shared = PEOPLE["people"] | {"unknown": theirs, "accounts": {"alex": ALEX, "kid": KID, "sam": "kitchen-sam"}}
    assert config(people=shared).people.unknown == theirs  # allowed by itself, and with an empty list
    assert config(people=shared | {"sounds_alike": []}).people.sounds_alike == ()
    who = "alex" if theirs == ALEX else "kid"
    with pytest.raises(ConfigError, match=f"sounds_alike needs an unknown account that is nobody's: '{theirs}' is also the account of {who}"):
        config(people=shared | {"sounds_alike": [["alex", "sam"]]})


async def test_a_session_tells_enrolled_voices_apart_by_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0] if np.abs(x).max() > 0.3 else [0.0, 1.0]))
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.enroll("kid", Role.CHILD, [np.array([0.0, 1.0])])
    store.save(tmp_path / "v.npz")
    dev, brain = FakeDevice(), Brain()
    async with running(dev, Stt("one", "two"), brain=brain, people=PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz")}):
        await dev.wake()
        for n, (level, who) in enumerate(((0.5, ALEX), (0.2, KID)), 1):
            await dev.say(noise(1.2, level=level))
            await until(lambda n=n: len(dev.heard) == n and dev.runs == n + 1)
            assert brain.access[-1].person == who


@pytest.mark.parametrize("more", [{}, {"newcomers": {"robin": "kitchen-robin"}}])
def test_a_device_does_not_start_while_somebodys_voice_is_missing(tmp_path, monkeypatch, more):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: x)
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "v.npz")
    with pytest.raises(ConfigError, match="no enrolled voice for: kid"):
        Session(config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz")} | more), environ={"ESP_TOKEN": "x"}, vad_factory=EnergyVad)


async def test_only_what_the_consenting_persons_voice_said_is_recorded(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX}
    dev = FakeDevice()
    async with running(dev, Stt("one", "two", "three", "", "four"), picker=Picker(ALEX, KID, ALEX, ALEX), environ=env,
                       room={"account": ALEX}, **PEOPLE):
        await dev.wake()
        for n, level in enumerate((0.2, 0.8, 0.4), 1):
            await dev.say(noise(0.6, level=level))
            await until(lambda n=n: len(dev.heard) == n and dev.runs == n + 1)
        await dev.say(noise(0.6, level=0.9))  # no words, so nobody was recognized
        await until(lambda: dev.state == "IDLE")
        await dev.wake()
        await dev.say(noise(0.6, level=0.3))
        await until(lambda: len(dev.heard) == 4)
    (call,) = (tmp_path / "raw").iterdir()
    loudest = []
    for f in call.glob("*.wav"):
        with wave.open(str(f)) as w:
            loudest.append(np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int)))
    mic = max(loudest, key=len) / 32767
    assert 0.35 < mic.max() < 0.45
    starts = [e["offset_bytes"] // 2 for e in map(json.loads, (call / "events.jsonl").read_text().splitlines()) if e["event"] == "run_start"]
    each = [mic[a:b] for a, b in zip(starts, [*starts[1:], len(mic)], strict=True)]
    assert [round(float(m.max()), 1) for m in each] == [0.2, 0.4, 0.3]  # each of that person's requests, whole, and no other
    assert all((m > 0).sum() > 0.55 * 16000 for m in each)


@pytest.mark.parametrize("account, kept", [(ALEX, 1), ("*", 3)])
def test_only_turns_recognized_by_themselves_are_kept_for_one_person_and_all_for_everyone(tmp_path, account, kept):
    store = ProfileStore()
    for k, name in enumerate(("alex", "kid")):
        store.enroll(name, Role.ADULT, [np.eye(4)[k]])
    picker = VoicePicker(lambda x: x[:4], store, {"alex": ALEX, "kid": KID}, SOMEONE)
    recorder = Recorder(str(tmp_path), account, by_voice=True)
    recording = RecordingPicker(picker, recorder)
    how = []
    for v in ((1, 0, 0, 0), (0.2, 0, 1, 0), (0.0, 0, 1, 0)):  # Alex, then somebody in Alex's session, then clearly nobody known
        x = np.zeros(48000, "<i2")
        x[:4] = np.array(v) * 8000
        asyncio.run(recording.pick(x.tobytes()))
        how.append(recording.known_by.how)
    recorder.close()
    assert how == ["voice", "session", "none"]
    (log,) = tmp_path.glob("*/events.jsonl")
    events = [json.loads(line)["event"] for line in log.read_text().splitlines()]
    assert events.count("recognized" if account == "*" else "run_start") == kept


def test_a_core_that_does_not_know_sessions_gets_none(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: x)
    store = ProfileStore()
    for name in ("alex", "kid"):
        store.enroll(name, Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "v.npz")
    core = Brain()
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz")}).people
    for made in (people.load_picker(cfg, core), people.introductions(replace(cfg, still_learning=True), core)._voices):
        core.__dict__.pop("knows_voice_sessions", None)
        assert not made._picker._sessions()  # it does not say
        core.knows_voice_sessions = False
        assert not made._picker._sessions()
        core.knows_voice_sessions = True
        assert made._picker._sessions()


@pytest.mark.parametrize("more", [{}, {"still_learning": True}])
def test_a_running_device_asks_its_own_core_whether_it_knows_sessions(tmp_path, monkeypatch, more):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: x)
    store = ProfileStore()
    for name in ("alex", "kid"):
        store.enroll(name, Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "v.npz")
    core = Brain()
    core.knows_voice_sessions = False
    s = Session(config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz")} | more), environ={"ESP_TOKEN": "x"}, brain=core, vad_factory=EnergyVad)
    voices = getattr(s.core._person_picker, "_voices", s.core._person_picker)
    assert not voices._picker._sessions()
    core.knows_voice_sessions = True
    assert voices._picker._sessions()


@pytest.mark.parametrize("certain, kept", [(True, 1), (False, 0)])
def test_a_device_that_introduces_people_keeps_certain_turns_too(tmp_path, monkeypatch, certain, kept):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.enroll("kid", Role.CHILD, [np.array([0.0, 1.0])])
    store.save(tmp_path / "v.npz")
    brain = Brain()
    brain.knows_voice_sessions = True
    picker = people.introductions(config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz"), "still_learning": True}).people, brain)
    recorder = Recorder(str(tmp_path / "raw"), ALEX, by_voice=True)
    recording = RecordingPicker(picker, recorder)
    if not certain:
        picker._voices._picker._last = "alex", picker._voices._picker._clock()
    assert asyncio.run(recording.pick(bytes(2 * 16000 * 2 if certain else 16000))) == ALEX
    recorder.close()
    (log,) = (tmp_path / "raw").glob("*/events.jsonl")
    assert log.read_text().count("run_start") == kept


async def test_the_rest_of_a_long_reply_is_not_read_to_somebody_else():
    class Long(Brain):
        async def reply(self, text, history, access, **kw):
            await super().reply(text, history, access, **kw)
            return " ".join(f"This is sentence number {i} of it." for i in range(20)) if text == "one" else "Hm."

    dev, brain = FakeDevice(speed=40), Long()
    async with running(dev, Stt("one", "go on", "go on"), brain=brain, picker=Picker(ALEX, KID, ALEX), **PEOPLE):
        await dev.wake()
        for n in (1, 2, 3):
            await dev.say(SPEECH)
            await until(lambda n=n: len(dev.heard) == n and dev.runs == n + 1, 15)
    assert brain.asked == ["one", "go on"] and brain.access[-1].person == KID  # and then it is read to Alex, whose it is


class SlowPicker(Picker):
    def __init__(self, *accounts: str) -> None:
        super().__init__(*accounts)
        self.go = asyncio.Event()

    async def pick(self, pcm: bytes) -> str:
        await self.go.wait()
        return self.accounts.pop(0)


async def test_a_late_answer_about_the_last_request_does_not_touch_the_next_one(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX}
    dev, picker, stt = FakeDevice(), SlowPicker(ALEX, KID), Stt("one", "two")
    async with running(dev, stt, picker=picker, environ=env, **PEOPLE) as s:
        await dev.wake()
        await dev.say(noise(0.6))
        await until(lambda: len(stt.heard) == 1)
        await dev.button()
        await dev.wake()
        next_one = asyncio.create_task(dev.say(noise(1.2, level=0.8)))
        await asyncio.sleep(0.02)
        before = s.transport.speaker
        picker.go.set()
        await until(lambda: not picker.accounts, 15)
        await next_one
        assert before.identity == SOMEONE and len(stt.heard) == 2 and len(stt.heard[1]) > 1.1 * 32000  # one whole sentence
    for f in (tmp_path / "raw").rglob("*.wav"):
        with wave.open(str(f)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int)
        assert not len(pcm) or np.abs(pcm).max() < 0.3 * 32767


async def test_a_late_answer_does_not_record_a_run_that_was_called_off_meanwhile(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX}
    dev, picker, stt = FakeDevice(), SlowPicker(ALEX), Stt("one")
    async with running(dev, stt, picker=picker, environ=env, **PEOPLE):
        await dev.wake()
        await dev.say(noise(0.6))
        await until(lambda: len(stt.heard) == 1)
        await dev.button()
        await dev.wake()
        other = asyncio.create_task(dev.say(noise(3, level=0.8)))
        await asyncio.sleep(0.03)
        await dev.button()
        await other
        picker.go.set()
        await until(lambda: not picker.accounts)
        await asyncio.sleep(0.05)
    peaks = []
    for f in (tmp_path / "raw").rglob("*.wav"):
        with wave.open(str(f)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int)
        peaks.append(np.abs(pcm).max() / 32767 if len(pcm) else 0)
    assert 0.15 < max(peaks) < 0.3  # the request itself, and nothing of the other person


async def test_an_older_request_does_not_decide_about_a_newer_one(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX}
    async with running(FakeDevice(), Stt(), picker=Picker(), environ=env, **PEOPLE) as s:
        t = s.transport
        t.turn_started()
        t.turn_started()
        t.talking_with(KID)
        assert t.speaker.identity == SOMEONE
        t.turn_ended()
        t.talking_with(KID)
        assert t.speaker.identity == KID


@pytest.mark.parametrize("account", [ACCOUNT, SOMEONE])
def test_only_the_account_of_an_enrolled_voice_can_be_recorded(tmp_path, account):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": account, "ESP_TOKEN": "x"}
    with pytest.raises(ConfigError, match="one of the voices|not an account of this device"):
        Session(config(recording={"consent": True}, **PEOPLE), environ=env, picker=Picker(), vad_factory=EnergyVad)


def test_the_unknown_account_is_not_recorded_even_when_it_is_somebodys(tmp_path):
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX, "ESP_TOKEN": "x"}
    with pytest.raises(ConfigError, match="one of the voices"):
        Session(config(recording={"consent": True}, people=PEOPLE["people"] | {"unknown": ALEX}), environ=env, picker=Picker(), vad_factory=EnergyVad)


def test_learn_and_who_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    monkeypatch.setattr("esphome_satellite.__main__.load_config", lambda path: config(
        people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices")}))
    wav = str(tmp_path / "a.wav")
    sf.write(wav, np.full(32000, 0.1), 16000)
    assert main(["learn", "alex", "--role", "adult", wav]) == 0 and main(["who", wav]) == 0
    out = capsys.readouterr().out
    assert "learned 'alex' (adult)" in out and "a.wav: alex 1.00" in out
    assert main(["learn", "alex", wav]) == 2


async def test_check_says_when_a_voice_is_not_learned_yet(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: x)
    monkeypatch.setattr("esphome_satellite.__main__.APIClient", lambda *a, **k: FakeDevice())
    monkeypatch.delenv("ESP_TOKEN", raising=False)
    monkeypatch.setattr("esphome_satellite.__main__.WyomingSynthesizer", lambda *a, **k: Tts())
    monkeypatch.setattr("esphome_satellite.__main__.WyomingTranscriber", lambda *a, **k: Stt())

    async def info(self):
        from types import SimpleNamespace as NS
        return NS(name="x", voice_assistant_feature_flags=4, project_version="1", esphome_version="1")

    async def connect(self, **kw):
        pass

    monkeypatch.setattr(FakeDevice, "device_info", info)
    monkeypatch.setattr(FakeDevice, "connect", connect)
    assert await check(config(**PEOPLE)) == 1
    out = capsys.readouterr().out
    assert "PROBLEM  [people] cannot read the voice profiles" in out
    assert "ok       recording is off" in out
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", "/dev/null/raw")
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", "*")
    assert await check(config(**PEOPLE)) == 1
    assert "PROBLEM  cannot inspect raw audio directory /dev/null/raw" in capsys.readouterr().out
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(tmp_path / "gone"))
    assert await check(config(**PEOPLE)) == 1
    assert f"recording is ON; the folder {tmp_path / 'gone'} is not there, so no sound is saved in it" in capsys.readouterr().out
    (tmp_path / "locked").mkdir(mode=0o500)
    monkeypatch.setenv("ONMYSAYSO_RAW_AUDIO_DIR", str(tmp_path / "locked" / "raw"))
    assert await check(config(**PEOPLE)) == 1
    assert "PROBLEM  call recording OFF (misconfigured): cannot create raw audio directory" in capsys.readouterr().out


def by_loudness(x):  # a voice is how loud it is
    return np.eye(8)[round(float(np.sqrt(np.mean(np.square(x[len(x) // 4:len(x) // 2])))) * 20)]


async def talk(tmp_path, monkeypatch, said, *, environ=None, **more):
    """What is said at a device where Robin may be introduced: (loudness, words)."""
    def voice(k: int, seconds: float = 6.0) -> bytes:
        return noise(seconds, k / 20 * 3 ** 0.5)

    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.eye(8)[2]])
    store.save(tmp_path / "voices.npz")
    monkeypatch.setattr(people, "load_embedder", lambda model: by_loudness)
    new = {"people": {"profiles": str(tmp_path / "voices.npz"), "unknown": SOMEONE, "accounts": {"alex": ALEX}, "newcomers": {"robin": "kitchen-robin"}} | more}
    dev, brain, tts = FakeDevice(speed=20), Brain(), Tts()
    async with running(dev, Stt(*[t for _, t in said]), tts, brain, **({"environ": environ} if environ else {}), **new) as s:
        assert "kitchen-robin" in [p.identity for p in s.transport.speakers]
        for i, (who, words) in enumerate(said, 1):
            then = "IDLE" if words == "Stop." else "STREAMING_MICROPHONE"
            if dev.state == "IDLE":
                await dev.wake()
            await dev.say(voice(who))
            await until(lambda i=i, then=then: len(dev.heard) == i and dev.state == then)
    return tts, brain, ProfileStore.load(tmp_path / "voices.npz")


async def test_somebody_new_is_introduced_aloud_and_then_has_their_own_turns(tmp_path, monkeypatch):
    tts, brain, _ = await talk(tmp_path, monkeypatch, [(2, "Meet Robin."), (6, "Yes."), *[(6, "A story.")] * 4, (2, "Yes."), (6, "What time is it?")])
    assert tts.said[0].startswith("Hi Robin") and brain.asked == ["What time is it?"]
    assert brain.access[-1].person == "kitchen-robin"


async def test_a_new_voice_is_not_saved_before_the_one_who_introduced_it_says_yes(tmp_path, monkeypatch):
    tts, _, store = await talk(tmp_path, monkeypatch, [(2, "Meet Robin."), (6, "Yes."), *[(6, "A story.")] * 4, (6, "Yes.")])
    assert any("was that Robin" in line for line in tts.said) and "robin" not in store.roles


async def test_a_child_is_introduced_with_the_yes_of_an_adult_and_stays_a_child(tmp_path, monkeypatch):
    tts, _, store = await talk(tmp_path, monkeypatch, [(2, "Meet Robin."), (6, "Yes."), (2, "Yes."), *[(6, "A story.")] * 5], children=["robin"])
    assert tts.said[0].endswith("learn Robin's voice.") and tts.said[1].endswith("learn Robin's voice.") and store.roles["robin"] is Role.CHILD


async def test_stop_ends_an_introduction_at_the_device(tmp_path, monkeypatch):
    _, brain, store = await talk(tmp_path, monkeypatch, [(2, "Meet Robin."), (2, "Stop."), (6, "Yes.")])
    assert brain.asked == ["Yes."] and "robin" not in store.roles


async def test_a_households_own_words_for_private_reach_the_running_device(tmp_path, monkeypatch):
    said = [(2, "Meet Robin."), (6, "Yes."), (6, "Between us, I was ill.")]
    tts, brain, _ = await talk(tmp_path, monkeypatch, said, private_phrases=["between us"])
    assert brain.asked == ["Between us, I was ill."]
    assert tts.said[-1].startswith("Here is the answer. Robin, what did you do today?")  # one utterance: after it the device listens


@pytest.mark.parametrize("recorded", [False, True])
async def test_a_name_that_is_said_counts_where_voices_are_still_learned(tmp_path, monkeypatch, recorded):
    monkeypatch.setitem(globals(), "by_loudness", embed_of(by_loudness))
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX} if recorded else None
    _, brain, _ = await talk(tmp_path, monkeypatch, [(6, "Hi, it's Alex.")], environ=env, still_learning=True)
    assert [a.person for a in brain.access] == [ALEX]


def embed_of(plain):
    return lambda x: v if (v := plain(x))[2] else np.array([0, 0, 0.3, 0, 0, 0, 0.95, 0])


async def test_a_device_without_introductions_stops_knowing_a_forgotten_voice(tmp_path, monkeypatch):
    path, store = tmp_path / "voices.npz", ProfileStore()
    for k, name in ((2, "alex"), (6, "kid")):
        store.enroll(name, Role.ADULT, [np.eye(8)[k]])
    store.save(path)
    monkeypatch.setattr(people, "load_embedder", lambda model: by_loudness)
    dev, brain = FakeDevice(speed=20), Brain()
    async with running(dev, Stt("One.", "Two."), Tts(), brain, people=PEOPLE["people"] | {"profiles": str(path)}):
        await dev.wake()
        await dev.say(noise(3, 6 / 20 * 3 ** 0.5))
        await until(lambda: len(brain.asked) == 1 and dev.runs == 2)
        with changing(path) as now:
            now.forget("kid")
        await dev.say(noise(3, 6 / 20 * 3 ** 0.5))
        await until(lambda: len(brain.asked) == 2)
    assert [a.person for a in brain.access] == [KID, SOMEONE]


def test_learning_from_a_file_keeps_what_a_running_device_changed_meanwhile(tmp_path, monkeypatch):
    path = tmp_path / "voices.npz"
    store = ProfileStore()
    for k, name in enumerate(("alex", "sam")):
        store.enroll(name, Role.ADULT, [np.eye(8)[k]])
    store.save(path)

    def embed(x):
        with changing(path) as now:
            if "sam" in now.roles:
                now.forget("sam")
        return np.eye(8)[5]

    monkeypatch.setattr(people, "load_embedder", lambda model: embed)
    monkeypatch.setattr(people, "read", lambda f: np.full(16000 * 4, 0.1, dtype=np.float32))
    who = config(people={"profiles": str(path), "unknown": SOMEONE, "accounts": {"alex": ALEX}}).people
    people.learn_voice(who, "kid", "child", [tmp_path / "a.wav"])
    assert set(ProfileStore.load(path).roles) == {"alex", "kid"}


@pytest.mark.parametrize("newcomers", [{"alex": "kitchen-new"}, {"Robin": "kitchen-new"}, {"robin": SOMEONE}, {"robin": ALEX}, {"robin": "x", "pat": "x"}, "robin"])
def test_each_newcomer_needs_a_name_and_an_account_of_their_own(newcomers):
    with pytest.raises(ConfigError, match="newcomers"):
        config(people=PEOPLE["people"] | {"newcomers": newcomers})


@pytest.mark.parametrize("phrases", ["between us", [""], [1]])
def test_private_phrases_are_a_list_of_words(phrases):
    with pytest.raises(ConfigError, match="private_phrases"):
        config(people=PEOPLE["people"] | {"private_phrases": phrases})


def test_an_enrolled_person_may_be_a_child():
    cfg = config(people=PEOPLE["people"] | {"children": ["alex"]})
    assert {s.identity: s.ceiling for s in cfg.speakers()}[ALEX] == Tier.RESTRICTED


@pytest.mark.parametrize("children", ["robin", ["pat"]])
def test_children_are_people_of_this_device(children):
    with pytest.raises(ConfigError, match="children"):
        config(people=PEOPLE["people"] | {"newcomers": {"robin": "kitchen-robin"}, "children": children})


async def test_the_assistant_and_the_recording_are_told_how_a_voice_was_known(tmp_path):
    class Knowing(Picker):
        async def pick(self, pcm):
            account = await super().pick(pcm)
            self.known_by = KnownBy("voice") if account == ALEX else KnownBy("none", "not_alike", "alex")
            return account

    class Told(Brain):
        accepts_known_by = True

        async def reply(self, text, history, access, *, known_by=None):
            told.append(known_by)
            return await super().reply(text, history, access)

    told, dev = [], FakeDevice()
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}
    async with running(dev, Stt("one", "two"), brain=Told(), picker=Knowing(ALEX, SOMEONE), environ=env, **PEOPLE):
        await dev.wake()
        for n in (1, 2):
            await dev.say(SPEECH)
            await until(lambda n=n: len(dev.heard) == n and dev.runs == n + 1)
    assert told == [KnownBy("voice"), KnownBy("none", "not_alike", "alex")]
    (log,) = tmp_path.glob("*/events.jsonl")
    seen = [e for e in map(json.loads, log.read_text().splitlines()) if e["event"] == "recognized"]
    assert [(e["how"], e["why"], e["nearest"]) for e in seen] == [("voice", "", ""), ("none", "not_alike", "alex")]


def limits(cfg):
    p = cfg.people
    return p.threshold, p.margin, p.short_threshold, p.joined_threshold, p.joined_margin, p.keep_s, p.stay_threshold, p.judge_s, p.close_call_ends


def test_one_setting_says_how_easily_a_voice_is_accepted():
    def at(**more):
        return config(people=PEOPLE["people"] | more)

    assert limits(at()) == limits(at(sensitivity="balanced")) == (0.4, 0.05, 0.3, 0.5, 0.05, 180, 0.15, 2.5, False)
    assert limits(at(sensitivity="relaxed")) == (0.3, 0.05, 0.2, 0.4, 0.05, 300, 0.1, 2.5, False)
    assert limits(at(sensitivity="strict")) == (0.5, 0.1, 0.4, 0.55, 0.1, 60, 0.25, 0, True)
    assert limits(at(sensitivity="relaxed", threshold=0.45)) == (0.45, 0.05, 0.2, 0.4, 0.05, 300, 0.1, 2.5, False)  # what is set by itself counts
    assert "accepted: relaxed. A voice" in at(sensitivity="relaxed").who_line()
    assert "accepted: strict, with close_call_ends = false. A" in at(sensitivity="strict", close_call_ends=False).who_line()
    assert "accepted: relaxed, with threshold = 0.45. A voice" in at(sensitivity="relaxed", threshold=0.45).who_line()


@pytest.mark.parametrize("level", ["loose", "", 1, True, ["strict"]])
def test_an_unknown_level_is_an_error(level):
    with pytest.raises(ConfigError, match="sensitivity must be one of relaxed, balanced, strict"):
        config(people=PEOPLE["people"] | {"sensitivity": level})


@pytest.mark.parametrize("roles", [("child", "adult"), ("adult", "child")])
def test_voices_that_share_an_account_get_no_more_than_the_least_of_them(roles):
    cfg = config(people=PEOPLE["people"] | {"accounts": {"one": ALEX, "two": ALEX}})
    assert cfg.ceiling(ALEX, {"one": Role(roles[0]), "two": Role(roles[1])}, recognized=True) == Tier.RESTRICTED


async def test_a_running_device_gives_a_child_by_learnt_role_a_childs_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([0.0, 1.0])])
    store.enroll("kid", Role.CHILD, [np.array([1.0, 0.0])])
    store.save(tmp_path / "v.npz")
    dev, brain = FakeDevice(), Brain()
    sections = {"people": PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz")}}
    async with running(dev, Stt("open it"), brain=brain, **sections):
        await dev.wake()
        await dev.say(noise(2.5))
        await until(lambda: brain.access)
    assert brain.access[0].person == KID and brain.access[0].profile != "adult"


@pytest.mark.parametrize(("how", "plays", "ceiling", "drop"), [
    ("session", False, Tier.ADULT, False),
    ("voice", True, Tier.ADULT, False),
    ("session", True, Tier.RESTRICTED, True),
    ("none", True, Tier.RESTRICTED, True),
    ("none", False, Tier.RESTRICTED, False),
])
async def test_while_something_plays_only_this_very_turns_voice_counts(tmp_path, how, plays, ceiling, drop):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "voices.npz")
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")},
                 while_playing={"sources": ["media_player.den"]})

    class Says:
        known_by, certain = KnownBy(how), how == "voice"

        async def pick(self, pcm):
            return ALEX

    assert cfg.people is not None
    picker = CeilingPicker(Says(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           playback_mode=lambda: "careful" if plays else "off",
                           turn_source=lambda: TurnSource.WAKE)
    await picker.pick(b"")
    assert (picker.ceiling, picker.drop) == (ceiling, drop)


def test_ignore_unknown_is_refused_with_a_message_to_delete_the_line():
    for extra in ({}, PEOPLE):
        with pytest.raises(ConfigError, match="ignore_unknown.*delete"):
            config(**extra, while_playing={"sources": ["media_player.den"], "behavior": "button", "ignore_unknown": True})


async def test_a_dropped_turn_is_not_answered(tmp_path, monkeypatch):
    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([0.0, 1.0])])
    store.enroll("kid", Role.CHILD, [np.array([0.0, 1.0])])
    store.save(tmp_path / "v.npz")
    dev, brain = FakeDevice(), Brain()
    sections = {"people": PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz")},
                "while_playing": {"sources": ["media_player.den"]}}
    async with running(dev, Stt("open it"), brain=brain, **sections) as s:
        s._playback_heard(True)
        await dev.wake()
        await dev.say(noise(2.5))
        await until(lambda: dev.state == "IDLE" and s.transport.phase is Phase.IDLE)
        await asyncio.sleep(0.2)
        assert brain.asked == [] and dev.urls == []


@pytest.mark.parametrize("mode", ["careful", "button"])
@pytest.mark.parametrize(("source", "drop"), [
    (TurnSource.BUTTON, False),
    (TurnSource.WAKE, True),
    (TurnSource.FOLLOWUP, True),
    ("engaged", True),  # overloaded WakeGate value must NOT bypass unrecognized-voice drop
    ("button", True),   # bare string (not TurnSource enum) fails closed
    ("buton", True),    # typo fails closed
])
async def test_a_button_press_is_never_dropped_while_playing_but_keeps_restricted_rights(tmp_path, mode, source, drop):
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")},
                 while_playing={"sources": ["media_player.den"], "behavior": mode})

    class Unknown:
        known_by, certain = KnownBy("none"), False

        async def pick(self, pcm):
            return SOMEONE

    assert cfg.people is not None
    picker = CeilingPicker(Unknown(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           playback_mode=lambda: mode,
                           turn_source=lambda: source)  # type: ignore[arg-type,return-value]
    await picker.pick(b"")
    assert picker.drop is drop
    assert picker.ceiling == Tier.RESTRICTED


def test_ceiling_picker_requires_turn_source(tmp_path):
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")})

    class Unknown:
        known_by, certain = KnownBy("none"), False

        async def pick(self, pcm):
            return SOMEONE

    assert cfg.people is not None
    with pytest.raises(TypeError, match="turn_source"):
        CeilingPicker(Unknown(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling)  # type: ignore[call-arg]


async def test_a_button_press_from_an_unknown_voice_is_answered_in_button_mode_with_restricted_rights(tmp_path, monkeypatch, caplog):
    from esphome_satellite import session as sat_session
    from test_scenes import InMemoryAudioServer, SceneDevice

    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([0.0, 1.0])])
    store.enroll("kid", Role.CHILD, [np.array([0.0, 1.0])])
    store.save(tmp_path / "v.npz")

    srv = InMemoryAudioServer()
    monkeypatch.setattr(sat_session, "AudioServer", lambda loudspeaker=None: srv)
    dev = SceneDevice(srv, speed=40.0, wake_words=["okay_nabu"])
    brain, tts = Brain(reply="It is noon."), Tts()
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "v.npz")},
                 while_playing={"sources": ["media_player.den"], "behavior": "button"})

    with caplog.at_level(logging.WARNING, logger="esphome_satellite.session"):
        s = sat_session.Session(cfg, stt=Stt("what time is it"), tts=tts, brain=brain,
                                vad_factory=EnergyVad, stand_in=dev)
        task = asyncio.create_task(s.run())
        await until(lambda: s.transport.problem is None)
        try:
            s._playback_heard(True)
            await dev.wake(None)  # button press
            await dev.say(noise(2.5))
            def noted() -> bool:  # written when the turn ends, which can be after the device is quiet again
                return any("button press answered while wake words are off because of media_player.den" in r.message
                           for r in caplog.records)

            await until(lambda: brain.asked == ["what time is it"] and dev.state == "IDLE" and noted())
            assert brain.access[0].person == SOMEONE
            assert brain.access[0].profile == "unknown"
            assert tts.said == ["It is noon."]
        finally:
            s.quit()
            await asyncio.wait_for(task, 5)


@pytest.mark.parametrize("barge_in", [False, True])
async def test_follow_up_after_button_press_is_ordinary_again(tmp_path, monkeypatch, barge_in):
    from esphome_satellite import session as sat_session
    from test_scenes import InMemoryAudioServer, SceneDevice

    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(tmp_path / "v.npz")

    srv = InMemoryAudioServer()
    monkeypatch.setattr(sat_session, "AudioServer", lambda loudspeaker=None: srv)
    dev = SceneDevice(srv, speed=40.0, wake_words=["okay_nabu"])
    brain, tts = Brain(reply="It is noon."), Tts()
    cfg = config(people={"profiles": str(tmp_path / "v.npz"), "unknown": SOMEONE, "accounts": {"alex": ALEX}},
                 while_playing={"sources": ["media_player.den"], "behavior": "careful"},
                 listening={"listen_s": 2.0, "barge_in": barge_in})
    started_second = asyncio.Event()
    release_second = asyncio.Event()

    class GatedStt(Stt):
        def __init__(self):
            super().__init__("first", "second")
            self.calls = 0

        async def transcribe(self, pcm):
            self.calls += 1
            if self.calls == 2:
                started_second.set()
                await release_second.wait()
            return await super().transcribe(pcm)

    s = sat_session.Session(cfg, stt=GatedStt(), tts=tts, brain=brain,
                            vad_factory=EnergyVad, stand_in=dev)
    task = asyncio.create_task(s.run())
    await until(lambda: s.transport.problem is None)
    try:
        # Playback off: button press gets answered and opens follow-up listening.
        await dev.wake(None)
        assert s.transport.turn_source is TurnSource.BUTTON
        await dev.say(noise(2.5))
        await until(lambda: brain.asked == ["first"] and (s.transport.phase is Phase.LISTENING if barge_in else dev.state == "STREAMING_MICROPHONE"))
        # Speak a real follow-up request; playback turns on while STT runs so it reaches CeilingPicker.pick()
        # with playback_mode() == "careful". It must be treated as a follow-up (not a button press) and dropped.
        await dev.say(noise(2.5))
        await asyncio.wait_for(started_second.wait(), 5)
        s._playback_heard(True)
        release_second.set()
        await until(lambda: dev.state == "IDLE" and s.transport.phase is Phase.IDLE)
        await asyncio.sleep(0.1)
        assert s.transport.turn_source is TurnSource.FOLLOWUP
        assert brain.asked == ["first"]
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_tv_wake_turn_is_still_dropped_if_button_is_pressed_while_it_is_judged(tmp_path, monkeypatch):
    from esphome_satellite import session as sat_session
    from test_scenes import InMemoryAudioServer, SceneDevice

    monkeypatch.setattr(people, "load_embedder", lambda model: lambda x: np.array([1.0, 0.0]))
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(tmp_path / "v.npz")

    srv = InMemoryAudioServer()
    monkeypatch.setattr(sat_session, "AudioServer", lambda loudspeaker=None: srv)
    dev = SceneDevice(srv, speed=40.0, wake_words=["okay_nabu"])
    brain, tts = Brain(reply="It is noon."), Tts()
    cfg = config(people={"profiles": str(tmp_path / "v.npz"), "unknown": SOMEONE, "accounts": {"alex": ALEX}},
                 while_playing={"sources": ["media_player.den"], "behavior": "careful"},
                 listening={"listen_s": 2.0})
    in_stt = asyncio.Event()
    release_stt = asyncio.Event()

    class SlowFirstStt(Stt):
        def __init__(self):
            super().__init__("tv dialogue", "my question")
            self.calls = 0

        async def transcribe(self, pcm):
            self.calls += 1
            if self.calls == 1:
                in_stt.set()
                await release_stt.wait()
            return await super().transcribe(pcm)

    s = sat_session.Session(cfg, stt=SlowFirstStt(), tts=tts, brain=brain,
                            vad_factory=EnergyVad, stand_in=dev)
    task = asyncio.create_task(s.run())
    await until(lambda: s.transport.problem is None)
    try:
        s._playback_heard(True)
        await dev.wake("Okay Nabu")  # TV wakes the device
        await dev.say(noise(2.5))
        await asyncio.wait_for(in_stt.wait(), 5)
        # While the TV turn is in THINKING (STT running), the user cancels and presses the button for a new run.
        await s.transport.on_stop(abort=True)
        await dev.wake(None)
        assert s.transport.turn_source is TurnSource.BUTTON
        release_stt.set()
        await asyncio.sleep(0.2)
        assert brain.asked == []
    finally:
        s.quit()
        await asyncio.wait_for(task, 5)


async def test_while_something_plays_a_childs_rights_are_never_widened(tmp_path):
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz"), "children": ["kid"], "unknown_ceiling": "adult"},
                 while_playing={"sources": ["media_player.den"]})

    class Says:
        known_by, certain = KnownBy("session"), False

        async def pick(self, pcm):
            return KID

    assert cfg.people is not None
    picker = CeilingPicker(Says(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           playback_mode=lambda: "careful",
                           turn_source=lambda: TurnSource.WAKE)
    await picker.pick(b"")
    assert picker.ceiling == Tier.RESTRICTED


async def test_while_something_plays_a_voice_joined_from_several_does_not_count(tmp_path):
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")}, while_playing={"sources": ["media_player.den"]})

    class Joined:
        known_by, certain = KnownBy("voice"), False

        async def pick(self, pcm):
            return ALEX

    assert cfg.people is not None
    picker = CeilingPicker(Joined(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           playback_mode=lambda: "careful",
                           turn_source=lambda: TurnSource.WAKE)
    await picker.pick(b"")
    assert picker.ceiling == Tier.RESTRICTED


async def test_while_something_plays_missing_known_by_fails_closed(tmp_path):
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")}, while_playing={"sources": ["media_player.den"]})

    class NoKnownBy:
        async def pick(self, pcm):
            return ALEX

    assert cfg.people is not None
    picker = CeilingPicker(NoKnownBy(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           playback_mode=lambda: "careful", turn_source=lambda: TurnSource.WAKE)
    await picker.pick(b"")
    assert picker.ceiling == Tier.RESTRICTED


def test_the_recording_picker_passes_on_whether_the_voice_was_certain():
    assert RecordingPicker(Picker(ALEX), Recorder.__new__(Recorder)).certain is True


def test_room_without_people_must_use_button_when_sources_set():
    for kind in ("private", "shared"):
        with pytest.raises(ConfigError, match="careful.*\\[people\\].*button"):
            config(room={"kind": kind}, while_playing={"sources": ["media_player.den"]})
        with pytest.raises(ConfigError, match="careful.*\\[people\\].*button"):
            config(room={"kind": kind}, while_playing={"sources": ["media_player.den"], "behavior": "careful"})
        with pytest.raises(ConfigError, match="off.*\\[people\\].*button"):
            config(room={"kind": kind}, while_playing={"sources": ["media_player.den"], "behavior": "off"})
        assert config(room={"kind": kind}, while_playing={"sources": ["media_player.den"], "behavior": "button"}).playback.behavior == "button"


@pytest.mark.parametrize(("kind", "how", "nearest", "alike", "ceiling"), [
    ("shared", "session", "", True, Tier.RESTRICTED),
    ("shared", "session", "alex", False, Tier.RESTRICTED),
    ("shared", "session", "kid", True, Tier.RESTRICTED),
    ("shared", "session", "alex", True, Tier.ADULT),
    ("shared", "voice", "", False, Tier.ADULT),
    ("private", "session", "", False, Tier.ADULT),
])
async def test_in_a_shared_room_a_turn_carried_over_keeps_the_rights_only_if_it_sounds_like_them(tmp_path, kind, how, nearest, alike, ceiling):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(tmp_path / "voices.npz")
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")}, room={"name": "den", "kind": kind})

    class Says:
        known_by, certain = KnownBy(how, nearest=nearest), how == "voice"

        async def pick(self, pcm):
            return ALEX

    Says.alike = alike
    assert cfg.people is not None
    picker = CeilingPicker(Says(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           turn_source=lambda: TurnSource.FOLLOWUP)
    await picker.pick(b"")
    assert picker.ceiling == ceiling


@pytest.mark.parametrize("name", ["alike", "certain", "meeting_restricted"])
def test_recording_passes_on_what_the_voice_check_says_about_a_turn(name):
    class Says:
        known_by, certain, alike, meeting_restricted = KnownBy("session", nearest="alex"), True, True, True

    assert getattr(RecordingPicker(Says(), None), name) is True


async def test_recording_picker_forwards_meeting_restricted_to_ceiling_picker(tmp_path):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "voices.npz")
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")},
                 room={"name": "den", "kind": "shared"})

    class Restricted:
        known_by, certain, alike, meeting_restricted = KnownBy("none", "not_alike"), False, False, True

        async def pick(self, pcm):
            return ALEX

    class QuietRecorder:
        def recognized(self, *args, **kwargs):
            pass

    assert cfg.people is not None
    rec_picker = RecordingPicker(Restricted(), QuietRecorder())
    picker = CeilingPicker(rec_picker, cfg.people, private=False, unknown_ceiling=Tier.ADULT,
                           turn_source=lambda: TurnSource.WAKE)
    got = await picker.pick(b"")
    assert got == SOMEONE and picker.ceiling is Tier.RESTRICTED


async def test_somebody_introduced_by_voice_keeps_their_rights_on_a_short_follow_up_like_anybody(tmp_path):
    store = ProfileStore()
    store.enroll("robin", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(tmp_path / "voices.npz")
    cfg = config(people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz"), "newcomers": {"robin": "kitchen-robin"}},
                 room={"name": "den", "kind": "shared"})

    class Says:
        known_by, certain, alike = KnownBy("session", nearest="robin"), False, True

        async def pick(self, pcm):
            return "kitchen-robin"

    assert cfg.people is not None
    picker = CeilingPicker(Says(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           turn_source=lambda: TurnSource.FOLLOWUP)
    await picker.pick(b"")
    assert picker.ceiling == Tier.ADULT


@pytest.mark.parametrize(("kind", "source", "between", "expected"), [
    ("shared", TurnSource.WAKE, ("alex", "kid"), Tier.RESTRICTED),
    ("private", TurnSource.WAKE, ("alex", "kid"), Tier.RESTRICTED),
    ("shared", TurnSource.FOLLOWUP, ("alex", "kid"), Tier.RESTRICTED),
    ("private", TurnSource.FOLLOWUP, ("alex", "kid"), Tier.RESTRICTED),
    ("shared", TurnSource.WAKE, ("alex", "teen"), Tier.TEEN),
    ("shared", TurnSource.WAKE, (), Tier.RESTRICTED),  # missing pair fails closed
])
async def test_between_two_caps_ceiling_at_lowest_of_pair_even_when_unknown_ceiling_is_adult(tmp_path, kind, source, between, expected):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.enroll("teen", Role.TEEN, [np.array([0.0, 1.0])])
    store.enroll("kid", Role.CHILD, [np.array([0.5, 0.5])])
    store.save(tmp_path / "voices.npz")
    cfg = config(
        people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz"), "unknown_ceiling": "adult", "children": ["kid"],
                                   "newcomers": {"teen": "kitchen-teen"}},
        room={"name": "den", "kind": kind},
    )

    class Between:
        known_by = KnownBy("none", "between_two", "", ("alex", "kid", "teen"), between=between)
        certain = False
        alike = False

        async def pick(self, pcm):
            return SOMEONE

    assert cfg.people is not None
    picker = CeilingPicker(Between(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           turn_source=lambda: source)
    assert await picker.pick(b"") == SOMEONE
    assert picker.ceiling == expected


async def test_between_with_non_between_why_still_forces_unknown_account(tmp_path):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.enroll("robin", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(tmp_path / "voices.npz")
    cfg = config(
        people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz"), "unknown_ceiling": "adult",
                                   "accounts": {"alex": ALEX, "robin": "kitchen-robin"}},
        room={"name": "den", "kind": "shared"},
    )

    class SessionBetween:
        known_by = KnownBy("session", "", "", ("alex", "robin"), between=("alex", "robin"))
        certain = False
        alike = True

        async def pick(self, pcm):
            return ALEX

    assert cfg.people is not None
    picker = CeilingPicker(SessionBetween(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           turn_source=lambda: TurnSource.FOLLOWUP)
    assert await picker.pick(b"") == SOMEONE
    assert picker.ceiling == Tier.ADULT  # both are adults, yet account is strictly unknown (no private memory)


async def test_between_two_adults_with_restricted_unknown_ceiling_sets_restricted(tmp_path):
    """Covers recognized=False in CeilingPicker when unknown_ceiling is restricted."""
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.enroll("robin", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(tmp_path / "voices.npz")
    cfg = config(
        people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz"), "unknown_ceiling": "restricted",
                                   "accounts": {"alex": ALEX, "robin": "kitchen-robin"}},
        room={"name": "den", "kind": "shared"},
    )

    class BetweenAdults:
        known_by = KnownBy("none", "between_two", "", ("alex", "robin"), between=("alex", "robin"))
        certain = False
        alike = False

        async def pick(self, pcm):
            return ALEX

    assert cfg.people is not None
    picker = CeilingPicker(BetweenAdults(), cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                           turn_source=lambda: TurnSource.WAKE)
    assert await picker.pick(b"") == SOMEONE
    assert picker.ceiling == Tier.RESTRICTED


def test_session_includes_persisted_voice_introduced_speakers_with_stored_roles(tmp_path):
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0])])
    store.enroll("robin", Role.TEEN, [np.array([0.0, 1.0])])
    store.mark_introduced("robin", by="alex", day="2026-12-01", at=1.0, account="voice-robin-aabbccdd")
    profiles = tmp_path / "voices.npz"
    store.save(profiles)
    cfg = config(people=PEOPLE["people"] | {"profiles": str(profiles)})
    s = Session(cfg, stand_in=FakeDevice(), stt=Stt(), tts=Tts(), brain=Brain(), picker=Picker(ALEX, SOMEONE),
                vad_factory=EnergyVad, environ={"KEY": "k"})
    ceilings = {sp.identity: sp.ceiling for sp in s.transport.speakers}
    assert ceilings["voice-robin-aabbccdd"] is Tier.TEEN


async def test_without_the_voice_model_the_device_is_served_and_everybody_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    store = ProfileStore()
    for name in ("alex", "kid"):
        store.enroll(name, Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "voices.npz")
    dev, brain = FakeDevice(), Brain()
    sections = {"people": PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")}}
    async with running(dev, Stt("one"), brain=brain, **sections) as s:
        assert "NO VOICE RECOGNITION" in s.state_line()
        await dev.wake()
        await dev.say(SPEECH)
        await until(lambda: brain.asked)
        assert brain.access[-1].person == SOMEONE and brain.access[-1].profile == "unknown"


@pytest.mark.parametrize("folder", ["others can read it", "cannot be made"])
def test_recording_that_cannot_be_written_refuses_to_start(tmp_path, folder):
    raw = tmp_path / "raw"
    if folder == "cannot be made":
        (tmp_path / "locked").mkdir(mode=0o500)
        raw = tmp_path / "locked" / "raw"
    else:
        raw.mkdir()
        raw.chmod(0o755)
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(raw), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*", "ESP_TOKEN": "x"}
    with pytest.raises(ConfigError, match=f"raw audio directory {raw}"):
        Session(config(recording={"consent": True}), environ=env, vad_factory=EnergyVad)


def test_one_persons_recording_says_it_writes_nothing_without_the_voice_model(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    store = ProfileStore()
    for name in ("alex", "kid"):
        store.enroll(name, Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "voices.npz")
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": str(tmp_path / "raw"), "ONMYSAYSO_RAW_AUDIO_ACCOUNT": ALEX, "ESP_TOKEN": "x"}
    s = Session(config(recording={"consent": True}, people=PEOPLE["people"] | {"profiles": str(tmp_path / "voices.npz")}),
                environ=env, vad_factory=EnergyVad)
    s.transport.problem = None
    assert "NOT RECORDING" in s.state_line() and "[RECORDING]" not in s.state_line() and "NOT RECORDING" in caplog.text


def test_a_request_off_the_record_is_taken_out_of_the_devices_own_recording(tmp_path):
    recorder = Recorder(str(tmp_path), EVERYONE)
    before, heard = b"\x01\x00" * 800, b"\x02\x00" * 800
    recorder.write(ALEX, before)
    recorder.write(ALEX, heard)
    satellite = SimpleNamespace(recorder=recorder)
    mark = EspTransport.recording_mark(satellite)  # type: ignore[arg-type]  # the two calls the voice core makes
    recorder.reply((ALEX,), b"\x03\x00" * 800)
    EspTransport.forget_recording(satellite, heard, mark)  # type: ignore[arg-type]
    recorder.close()
    sounds = {}
    for path in tmp_path.glob("*/*.wav"):
        with wave.open(str(path)) as saved:
            data = saved.readframes(saved.getnframes())
            sounds[len(data)] = data
    assert sounds[3200] == before + bytes(len(heard)) and sounds[1600] == bytes(1600)
