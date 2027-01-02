"""A hosted voice: it says everything except what the brain marked as staying home, which the local one says where there
is one. The local one also takes over when the service fails or is slow. All HTTP is a fake."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
import io
import json
import logging
import threading
import urllib.error

import numpy as np
import pytest

from onmysayso_voice.hosted_tts import SpokenVoice, no_redirect_opener
from onmysayso_voice.speakerid.access import Cap
from onmysayso_voice.transport import VoiceCore
from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber
from onmysayso_voice.transport.types import KeptHomeLine, VoicePermit
sys.path.append(str(Path(__file__).resolve().parent))
from test_stream_first_sentence import ADULT, LONG, drive, say, sentence

KEY = "fake-key-for-tests"
HOSTED = 1234  # the level of the fake service's audio


def run(core, t, script) -> None:
    """On the real clock, not the made-up one: the hosted voice fetches on a thread of its own, and a made-up clock jumps
    past its time limit whenever that thread has not answered yet."""
    asyncio.run(asyncio.wait_for(drive(core, t, script), 20))


class Answer:
    def __init__(self, pieces: list[bytes | Exception], gate: threading.Event | None = None) -> None:
        self.pieces, self.gate, self.closed = pieces, gate, threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.closed.set()

    def read(self, _n: int = -1) -> bytes:
        if not self.pieces:
            if self.gate is not None:
                self.gate.wait(5)
            return b""
        item = self.pieces.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Service:
    def __init__(self, *answers) -> None:
        self.answers, self.asked = list(answers), []

    def __call__(self, req, timeout):
        self.asked.append(json.loads(req.data).get("input") or json.loads(req.data)["text"])
        a = self.answers.pop(0) if self.answers else Answer([pcm(2400)])
        if isinstance(a, Exception):
            raise a
        return a


def pcm(samples: int) -> bytes:
    return np.full(samples, HOSTED, "<i2").tobytes()


class Local(StubSynthesizer):
    pass


def voice(service, local=None, **kw) -> SpokenVoice:
    return SpokenVoice(local or Local(), "elevenlabs", KEY, opener=service, **kw)


async def collect(chunks) -> bytes:
    return b"".join([c async for c in chunks])


def test_the_plain_synthesizer_call_is_the_hosted_voice_and_at_home_is_the_local_one() -> None:
    service, local = Service(), Local()
    v = voice(service, local)
    asyncio.run(collect(v.synthesize_at_home("secret words")))
    assert local.said == ["secret words"] and service.asked == []
    asyncio.run(collect(v.synthesize_pcm("hello")))
    assert service.asked == ["hello"]


def test_the_hosted_voice_is_given_at_the_local_rate() -> None:
    class Slower(Local):
        sample_rate = 12_000

    service, local = Service(Answer([pcm(12000), pcm(12000)])), Slower()
    v = voice(service, local)
    out = np.frombuffer(asyncio.run(collect(v.synthesize_pcm("hello"))), "<i2")
    assert v.sample_rate == 12_000 and abs(len(out) - 12000) < 200 and abs(int(np.median(out)) - HOSTED) < 5
    assert service.asked == ["hello"] and local.said == []


def test_without_a_local_voice_the_hosted_one_works_alone_and_a_failure_is_raised() -> None:
    service = Service(Answer([pcm(2400)]), OSError("down"))
    v = SpokenVoice(None, "elevenlabs", KEY, opener=service, sample_rate=16_000)
    assert v.synthesize_at_home is None and v.sample_rate == 16_000
    assert asyncio.run(collect(v.synthesize_pcm("hello")))
    with pytest.raises(OSError, match="down"):
        asyncio.run(collect(v.synthesize_pcm("again")))
    assert asyncio.run(collect(v.synthesize_pcm("and again"))), "the service is asked again at once: nothing else can speak"
    assert service.asked == ["hello", "again", "and again"]


@pytest.mark.parametrize("answer", [
    OSError("down"), urllib.error.HTTPError("u", 500, "no", {}, io.BytesIO()), Answer([]), Answer([OSError("reset")]),
    Answer([pcm(2400), OSError("reset")]),
])
def test_a_failing_service_means_the_local_voice_says_all_of_it(answer, caplog) -> None:
    service, local, now = Service(answer), Local(), [0.0]
    v = voice(service, local, clock=lambda: now[0])
    with caplog.at_level(logging.DEBUG):
        asyncio.run(collect(v.synthesize_pcm("the secret recipe")))
    assert local.said == ["the secret recipe"]
    assert "using the local voice" in caplog.text and KEY not in caplog.text and "recipe" not in caplog.text
    asyncio.run(collect(v.synthesize_pcm("next")))  # not asked again at once
    assert service.asked == ["the secret recipe"] and local.said[-1] == "next"
    now[0] = 61.0
    asyncio.run(collect(v.synthesize_pcm("later")))
    assert service.asked[-1] == "later" and local.said[-1] == "next"


def test_a_slow_service_means_the_local_voice() -> None:
    gate, local = threading.Event(), Local()
    v = voice(Service(Answer([], gate)), local, timeout_s=0.05)
    try:
        asyncio.run(asyncio.wait_for(collect(v.synthesize_pcm("hello")), 2))
    finally:
        gate.set()
    assert local.said == ["hello"]


def test_closing_the_audio_stops_the_download() -> None:
    gate = threading.Event()

    class Held(Answer):
        def read(self, n: int = -1) -> bytes:
            if len(self.pieces) < 100:  # the rest of the answer comes after the cut
                gate.wait(5)
            return super().read(n)

    answer = Held([pcm(2400)] * 100)
    local = Local()

    async def cut() -> None:
        chunks = voice(Service(answer), local).synthesize_pcm("hello")
        await anext(chunks)
        await chunks.aclose()  # what a barge-in does
        gate.set()

    asyncio.run(cut())
    assert answer.closed.wait(2) and local.said == []
    assert len(answer.pieces) > 90, "the rest was left unread"


def test_a_redirect_is_not_followed() -> None:
    handler = no_redirect_opener.__globals__["_NoRedirect"]()
    assert handler.redirect_request(None, None, 302, "Found", {}, "https://elsewhere.invalid/") is None


def test_the_permit_stays_home_once_it_has_to_and_tells_once() -> None:
    p = VoicePermit()
    assert not p.stays_home
    p.note(True)
    p.note(False)
    assert p.stays_home
    assert p.claim_notice() and not p.claim_notice()


# ---------------------------------------------------------------------------------------------- in a call

class Marked:
    """A brain that streams ``pieces`` of (text, does it stay home), as the core client does."""

    accepts_voice_context = True
    accepts_stream = True
    accepts_interim = True
    accepts_voice_permit = True

    def __init__(self, pieces, *, interim: str = "", waits: float = 0.0) -> None:
        self.pieces, self.interim, self.waits, self.calls = pieces, interim, waits, 0

    async def reply(self, text, history, access, *, voice_permit, listening_mode=None, reply_max_words=None,
                    on_delta=None, on_interim=None):
        self.calls += 1
        if self.interim and on_interim is not None:
            if self.pieces:
                voice_permit.note(self.pieces[0][1])  # a marked piece with no whole sentence yet came before the line
            on_interim(self.interim)
            await asyncio.sleep(self.waits)
        for piece, ok in self.pieces:
            voice_permit.note(ok)
            if on_delta is not None:
                on_delta(piece)
            await asyncio.sleep(0.03)
        return "".join(p for p, _ in self.pieces)


class Aloud(Local):
    async def synthesize_pcm(self, text):
        self.said.append(text)
        yield bytes(2 * int(0.05 * self.sample_rate))


def call(brain, texts=("tell me",), *, stream=True, at_home=True, **kw):
    t, local, service = FakeTransport(), Aloud(), Service()
    synth = voice(service, local) if at_home else SpokenVoice(None, "elevenlabs", KEY, opener=service)
    core = VoiceCore(transcriber=StubTranscriber(*texts), synthesizer=synth, brain=brain, guard_s=0,
                     game_timeout_s=0, stream_first_sentence=stream, **kw)
    t.add_speaker(ADULT)
    return t, core, local, service


async def until(cond) -> None:
    """Waits for what the test is about, never for a length of time: a busy computer may stop for a while."""
    end = asyncio.get_running_loop().time() + 10.0
    while not cond():
        assert asyncio.get_running_loop().time() < end, "never happened"
        await asyncio.sleep(0.01)


def hear(t, core, done, times: int = 1) -> None:
    """``times`` requests, each after what ``done(n)`` says of the reply before it."""
    async def script():
        for n in range(1, times + 1):
            await say(t, ADULT)
            await until(lambda n=n: done(n) and not core._floor.locked())

    run(core, t, script)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("kept", [True, False])
def test_a_reply_is_hosted_unless_it_stays_home(stream: bool, kept: bool) -> None:
    t, core, local, service = call(Marked([("The weather is fine. ", kept), ("Take a coat.", kept)]), stream=stream)
    hear(t, core, lambda _n: "coat" in " ".join(local.said if kept else service.asked))
    said = " ".join(local.said if kept else service.asked)
    assert "fine" in said and "coat" in said
    assert (service.asked if kept else local.said) == []


def test_a_brain_that_marks_nothing_is_said_by_the_hosted_voice() -> None:
    class Old(Marked):
        accepts_voice_permit = False

        async def reply(self, text, history, access, **kw):
            return "Hello to you."

    t, core, local, service = call(Old([]))
    hear(t, core, lambda _n: service.asked)
    assert service.asked == ["Hello to you."] and local.said == []


def test_what_follows_a_piece_that_stays_home_stays_home() -> None:
    first = "The weather today is fine. "
    t, core, local, service = call(Marked([(first, False), ("Your test result came back.", True)]))
    hear(t, core, lambda _n: local.said)
    assert service.asked == [first.strip()] and local.said == ["Your test result came back."]


@pytest.mark.parametrize("stream", [True, False])
def test_with_no_local_voice_a_kept_reply_is_still_said_and_says_so_once(stream: bool) -> None:
    t, core, local, service = call(Marked([("The result came back. ", True), ("All is well.", True)]), at_home=False,
                                   stream=stream)
    hear(t, core, lambda _n: "well" in " ".join(service.asked))
    said = " ".join(service.asked)
    assert said.count("couldn't keep this reply at home") == 1 and "result" in said and local.said == []


def test_with_no_local_voice_an_ordinary_reply_says_nothing_of_it() -> None:
    t, core, _local, service = call(Marked([("All is well.", False)]), at_home=False)
    hear(t, core, lambda _n: service.asked)
    assert service.asked == ["All is well."]


def test_the_line_said_while_a_tool_runs_is_hosted_and_the_kept_reply_is_not() -> None:
    t, core, local, service = call(Marked([("All done now.", True)], interim="Just a moment.", waits=0.2))
    hear(t, core, lambda _n: local.said)
    assert service.asked == ["Just a moment."] and local.said == ["All done now."]


@pytest.mark.parametrize("kept", [True, False])
def test_go_on_uses_the_voice_the_reply_had(kept: bool) -> None:
    brain = Marked([(LONG, kept)])
    t, core, local, service = call(brain, ("tell me", "go on"), reply_target_words=40)
    hear(t, core, lambda n: len(local.said if kept else service.asked) >= n, times=2)
    assert brain.calls == 1
    used, unused = (local.said, service.asked) if kept else (service.asked, local.said)
    assert used[-1] == " ".join(sentence(18, c) for c in "cd") and unused == []


@pytest.mark.parametrize("household", [False, True])
@pytest.mark.parametrize("kept", [False, True])
def test_a_notice_the_core_marked_is_said_at_home(household: bool, kept: bool) -> None:
    t, core, local, service = call(Marked([]))
    line = KeptHomeLine("Your timer is done.") if kept else "Your timer is done."
    used, unused = (local.said, service.asked) if kept else (service.asked, local.said)

    async def script():
        await until(lambda: core._transport is not None)
        if household:
            core._on_household_notify(ADULT.identity, "ann-1", line, 60)
        else:
            core._on_notify(ADULT.identity, "timer", line, None, 60)
        await until(lambda: used)

    run(core, t, script)
    assert used == ["Your timer is done."] and unused == []


@pytest.mark.parametrize("hosted", [True, False])
def test_the_brain_hears_of_a_hosted_voice_only_when_there_is_one(hosted: bool) -> None:
    told: list[bool] = []

    class Brain(Marked):
        def declare_hosted_voice(self) -> None:
            told.append(True)

    local = Aloud()
    VoiceCore(transcriber=StubTranscriber(), synthesizer=voice(Service(), local) if hosted else local, brain=Brain([]))
    assert told == ([True] if hosted else [])


@pytest.mark.parametrize("kept", [True, False])
def test_what_was_talked_over_and_is_told_later_keeps_its_place(kept: bool) -> None:
    t, core, local, service = call(Marked([("All is well.", False)]))
    core._untold[ADULT.identity] = [("The result came.", Cap.NONE, core._clock() + 60, True, kept)]
    hear(t, core, lambda _n: local.said if kept else service.asked)
    used, unused = (local.said, service.asked) if kept else (service.asked, local.said)
    assert " ".join(used) == "The result came. All is well." and unused == []


def test_with_no_local_voice_going_on_does_not_say_the_notice_again() -> None:
    t, core, _local, service = call(Marked([(LONG, True)]), ("tell me", "go on"), at_home=False, reply_target_words=40)
    hear(t, core, lambda n: len(service.asked) >= n, times=2)
    assert " ".join(service.asked).count("couldn't keep this reply at home") == 1


@pytest.mark.parametrize("at_home", [True, False])
def test_until_the_core_says_it_marks_the_voice_at_home_says_everything(at_home: bool) -> None:
    class Unmarking(Marked):
        core_marks_pieces = False

    t, core, local, service = call(Unmarking([("All is well.", False)]), at_home=at_home)
    used, unused = (local.said, service.asked) if at_home else (service.asked, local.said)
    hear(t, core, lambda _n: used)
    assert used == ["All is well."] and unused == []  # hosted alone speaks everything, with nothing said about it


def test_with_no_local_voice_a_conversation_is_told_once_that_it_cannot_be_kept_at_home() -> None:
    t, core, _local, service = call(Marked([("The result came back.", True)]), ("tell me", "and again"), at_home=False)
    hear(t, core, lambda n: " ".join(service.asked).count("result") >= n, times=2)
    assert " ".join(service.asked).count("couldn't keep this reply at home") == 1
