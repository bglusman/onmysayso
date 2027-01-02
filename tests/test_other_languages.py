"""Words in other scripts are kept, wake phrases may use any letters, and a reply in another language is spoken as written."""

import asyncio
from typing import Any

import pytest
from onmysayso_client.core_brain import CoreBrain, CoreConfig, _CoreClient
from onmysayso_protocol import messages as m
from onmysayso_voice.transport import TranscriptWakeDetector, VoiceCore
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber
from onmysayso_voice.transport.wake_gate import asks_stop_or_pause, is_closer, plain_words, says_stop
from onmysayso_voice.wake import match_wake, wake_exact


@pytest.mark.parametrize("text", [
    "stop не надо", "stop, 不要", "stop — لا", "stop नहीं", "please stop não",
])
def test_words_in_another_script_are_not_dropped_from_a_stop(text: str) -> None:
    assert not says_stop(text) and not is_closer(text) and not asks_stop_or_pause(text)


def test_plain_words_keeps_whole_words_of_any_script() -> None:
    assert plain_words("Não, pare.") == "não pare"
    assert plain_words("नहीं, रुको") == "नहीं रुको"  # vowel signs are part of the word
    assert plain_words("na\u0303o") == "não"  # decomposed and composed are one word
    assert plain_words("می\u200cخواهم") == "می\u200cخواهم"


@pytest.mark.parametrize("text", ["Stop 👍\ufe0f", "Okay, stop ❤\ufe0f!", "“Stop”…", "stop \u200d"])
def test_english_stop_is_still_a_stop_beside_marks_and_emoji(text: str) -> None:
    assert says_stop(text)


@pytest.mark.parametrize(("phrase", "heard", "command"), [
    ("björk", "Björk, turn on the light", "turn on the light"),
    ("björk", "um bj\u006f\u0308rk turn on the light", "turn on the light"),
    ("алиса", "Алиса, включи свет", "включи свет"),
    ("ok गूगल", "OK गूगल बत्ती जलाओ", "बत्ती जलाओ"),
    ("小爱同学", "小爱同学，开灯", "开灯"),
])
def test_a_wake_phrase_in_any_letters_wakes(phrase: str, heard: str, command: str) -> None:
    match = TranscriptWakeDetector((phrase,)).detect(heard, b"")
    assert match is not None and match.command.lstrip("，") == command


def test_an_exact_phrase_with_other_letters_ends_at_a_word() -> None:
    detector = TranscriptWakeDetector(("алиса",))
    assert detector.detect_exact("Алиса включи свет") is not None
    assert detector.detect_exact("Алисаа включи свет") is None
    assert detector.detect_exact("Алисаी") is None  # a vowel sign continues the word


def test_the_push_to_talk_matcher_reads_any_letters() -> None:
    assert match_wake("Алиса, включи свет", "алиса") == "включи свет"
    assert wake_exact("Алиса", "алиса")
    assert match_wake("bj rk lights", "björk") is None  # not its ASCII pieces


class _Brain(StubBrain):
    def __init__(self, reply: str, english: bool) -> None:
        super().__init__(reply)
        self.english_replies = english


@pytest.mark.parametrize(("english", "spoken"), [
    (True, "eleven forty-seven, 5 kilometers."),
    (False, "11:47, 5 km."),
])
def test_only_an_english_answer_is_respelled_for_the_voice(english: bool, spoken: str) -> None:
    async def go() -> list[str]:
        tts = StubSynthesizer()
        core = VoiceCore(transcriber=StubTranscriber("x"), synthesizer=tts, brain=_Brain("11:47, 5 km", english), guard_s=0)
        await core._speak(FakeTransport(), "11:47, 5 km", stays_home=lambda: None)
        return tts.said

    assert asyncio.run(go()) == [spoken]


class _WS:
    def __init__(self, reply: str) -> None:
        self.reply, self.closed = reply, False
        self._response = type("R", (), {"history": ()})()

    async def send_str(self, raw: str) -> None:
        return

    async def receive(self) -> Any:
        import aiohttp

        return type("Msg", (), {"type": aiohttp.WSMsgType.TEXT, "data": self.reply})()

    async def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("english", [True, False])
def test_the_client_learns_the_answer_language_from_the_core(english: bool) -> None:
    asyncio.run(_learns(english))


async def _learns(english: bool) -> None:
    hello = m.encode(m.HelloOk(1, "s1", "normal", True, False, features=["speaker_attestation"],
                               english_replies=None if english else False))
    ws = _WS(hello)

    class Session:
        trust_env, _default_proxy, closed = False, None, False

        async def ws_connect(self, *_a: Any, **_k: Any) -> _WS:
            return ws

    cfg = CoreConfig(url="wss://core.example.invalid/ws", device_id="gw", token_env="TOK")
    session: Any = Session()
    brain = CoreBrain(cfg, "tok", session=session)
    client: _CoreClient = brain._client_for("acct")

    async def identified(**_k: Any) -> bool:
        return True

    client._identify = identified  # type: ignore[method-assign]
    assert brain.english_replies is True
    await client._connect_and_identify()
    try:
        assert brain.english_replies is english
    finally:
        await client.close()
