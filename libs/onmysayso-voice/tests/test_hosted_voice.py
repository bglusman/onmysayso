"""A hosted voice beside the local one: used only for text the brain marked, and the local one says it when the service
fails, is slow or is cut. All HTTP is a fake."""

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
from onmysayso_voice.transport import VoiceCore
from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber
from onmysayso_voice.transport.types import HostedVoiceLine, VoicePermit
sys.path.append(str(Path(__file__).resolve().parent))
from test_stream_first_sentence import ADULT, LONG, run, say, sentence

KEY = "fake-key-for-tests"
HOSTED = 1234  # the level of the fake service's audio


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


def test_the_plain_synthesizer_call_is_the_local_voice() -> None:
    service, local = Service(), Local()
    asyncio.run(collect(voice(service, local).synthesize_pcm("secret words")))
    assert local.said == ["secret words"] and service.asked == []


def test_shareable_text_is_the_hosted_voice_at_the_local_rate() -> None:
    class Slower(Local):
        sample_rate = 12_000

    service, local = Service(Answer([pcm(12000), pcm(12000)])), Slower()
    v = voice(service, local)
    out = np.frombuffer(asyncio.run(collect(v.synthesize_shareable("hello"))), "<i2")
    assert v.sample_rate == 12_000 and abs(len(out) - 12000) < 200 and abs(int(np.median(out)) - HOSTED) < 5
    assert service.asked == ["hello"] and local.said == []


@pytest.mark.parametrize("answer", [
    OSError("down"), urllib.error.HTTPError("u", 500, "no", {}, io.BytesIO()), Answer([]), Answer([OSError("reset")]),
    Answer([pcm(2400), OSError("reset")]),
])
def test_a_failing_service_means_the_local_voice_says_all_of_it(answer, caplog) -> None:
    service, local, now = Service(answer), Local(), [0.0]
    v = voice(service, local, clock=lambda: now[0])
    with caplog.at_level(logging.DEBUG):
        asyncio.run(collect(v.synthesize_shareable("the secret recipe")))
    assert local.said == ["the secret recipe"]
    assert "using the local voice" in caplog.text and KEY not in caplog.text and "recipe" not in caplog.text
    asyncio.run(collect(v.synthesize_shareable("next")))  # not asked again at once
    assert service.asked == ["the secret recipe"] and local.said[-1] == "next"
    now[0] = 61.0
    asyncio.run(collect(v.synthesize_shareable("later")))
    assert service.asked[-1] == "later" and local.said[-1] == "next"


def test_a_slow_service_means_the_local_voice() -> None:
    gate, local = threading.Event(), Local()
    v = voice(Service(Answer([], gate)), local, timeout_s=0.05)
    try:
        asyncio.run(asyncio.wait_for(collect(v.synthesize_shareable("hello")), 2))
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
        chunks = voice(Service(answer), local).synthesize_shareable("hello")
        await anext(chunks)
        await chunks.aclose()  # what a barge-in does
        gate.set()

    asyncio.run(cut())
    assert answer.closed.wait(2) and local.said == []
    assert len(answer.pieces) > 90, "the rest was left unread"


def test_a_redirect_is_not_followed() -> None:
    handler = no_redirect_opener.__globals__["_NoRedirect"]()
    assert handler.redirect_request(None, None, 302, "Found", {}, "https://elsewhere.invalid/") is None


def test_the_permit_starts_at_no_and_does_not_come_back() -> None:
    p = VoicePermit()
    assert not p.shareable
    p.note(True)
    assert p.shareable
    p.note(False)
    p.note(True)
    assert not p.shareable


# ---------------------------------------------------------------------------------------------- in a call

class Marked:
    """A brain that streams ``pieces`` of (text, may it be shared), as the core client does."""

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


def call(brain, texts=("tell me",), *, stream=True, **kw):
    t, local, service = FakeTransport(), Aloud(), Service()
    core = VoiceCore(transcriber=StubTranscriber(*texts), synthesizer=voice(service, local), brain=brain, guard_s=0,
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
@pytest.mark.parametrize("ok", [True, False])
def test_a_reply_is_hosted_only_when_marked(stream: bool, ok: bool) -> None:
    t, core, local, service = call(Marked([("The weather is fine. ", ok), ("Take a coat.", ok)]), stream=stream)
    hear(t, core, lambda _n: "coat" in " ".join(service.asked if ok else local.said))
    said = " ".join(service.asked if ok else local.said)
    assert "fine" in said and "coat" in said
    assert (local.said if ok else service.asked) == []


def test_a_brain_that_marks_nothing_keeps_the_local_voice() -> None:
    class Old(Marked):
        accepts_voice_permit = False

        async def reply(self, text, history, access, **kw):
            return "Hello to you."

    t, core, local, service = call(Old([]))
    hear(t, core, lambda _n: local.said)
    assert local.said == ["Hello to you."] and service.asked == []


def test_what_follows_an_unmarked_piece_stays_at_home() -> None:
    first = "The weather today is fine. "
    t, core, local, service = call(Marked([(first, True), ("Your test result came back.", False)]))
    hear(t, core, lambda _n: local.said)
    assert service.asked == [first.strip()] and local.said == ["Your test result came back."]


def test_the_line_said_while_a_tool_runs_is_local_and_the_marked_reply_is_not() -> None:
    t, core, local, service = call(Marked([("All done now.", True)], interim="Just a moment.", waits=0.2))
    hear(t, core, lambda _n: service.asked)
    assert local.said == ["Just a moment."] and service.asked == ["All done now."]


@pytest.mark.parametrize("ok", [True, False])
def test_go_on_uses_the_voice_the_reply_had(ok: bool) -> None:
    brain = Marked([(LONG, ok)])
    t, core, local, service = call(brain, ("tell me", "go on"), reply_target_words=40)
    hear(t, core, lambda n: len(service.asked if ok else local.said) >= n, times=2)
    assert brain.calls == 1
    used, unused = (service.asked, local.said) if ok else (local.said, service.asked)
    assert used[-1] == " ".join(sentence(18, c) for c in "cd") and unused == []


def test_a_notice_without_the_mark_is_local() -> None:
    t, core, local, service = call(Marked([]))

    async def script():
        await until(lambda: core._transport is not None)
        core._on_notify(ADULT.identity, "timer", "Your pasta timer is done.", "pasta", 60)
        await until(lambda: local.said)

    run(core, t, script)
    assert local.said == ["Your pasta timer is done."] and service.asked == []


@pytest.mark.parametrize("household", [False, True])
def test_a_notice_the_core_marked_is_said_by_the_hosted_voice(household: bool) -> None:
    t, core, local, service = call(Marked([]))
    line = HostedVoiceLine("Your timer is done.")

    async def script():
        await until(lambda: core._transport is not None)
        if household:
            core._on_household_notify(ADULT.identity, "ann-1", line, 60)
        else:
            core._on_notify(ADULT.identity, "timer", line, None, 60)
        await until(lambda: service.asked)

    run(core, t, script)
    assert service.asked == ["Your timer is done."] and local.said == []


def test_other_words_put_in_place_of_a_marked_notice_are_local() -> None:
    t, core, local, service = call(Marked([]))

    async def unreadable():
        raise RuntimeError("no roster")

    t.roster = unreadable

    async def script():
        await until(lambda: core._transport is not None)
        core._on_notify(ADULT.identity, "timer", HostedVoiceLine("Your timer is done."), None, 60)
        await until(lambda: local.said)

    run(core, t, script)
    assert local.said == ["A timer is done."] and service.asked == []


@pytest.mark.parametrize("hosted", [True, False])
def test_the_brain_hears_of_a_hosted_voice_only_when_there_is_one(hosted: bool) -> None:
    told: list[bool] = []

    class Brain(Marked):
        def declare_hosted_voice(self) -> None:
            told.append(True)

    local = Aloud()
    VoiceCore(transcriber=StubTranscriber(), synthesizer=voice(Service(), local) if hosted else local, brain=Brain([]))
    assert told == ([True] if hosted else [])
