"""Every example in docs/interfaces/client-protocol.md parses with the library, in the direction it is labelled.

Examples are fenced blocks tagged ``json c2s`` (client to server) or ``json s2c``. A seeded broken example must
fail, and the spec must keep the rules the page and the mock rely on.
"""

import re
from pathlib import Path

import pytest

from onmysayso_protocol import messages as m

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "interfaces" / "client-protocol.md"
BLOCK = re.compile(r"```json (c2s|s2c)\n(.*?)\n```", re.S)


def examples(text: str) -> list[tuple[str, str]]:
    return BLOCK.findall(text)


def check(direction: str, raw: str):
    return (m.parse_client if direction == "c2s" else m.parse_server)(raw)


def test_every_spec_example_parses():
    found = examples(SPEC.read_text())
    assert len(found) >= 15
    for direction, raw in found:
        check(direction, raw)


def test_every_message_type_has_an_example():
    seen = {check(d, raw).type for d, raw in examples(SPEC.read_text())}
    wire = {c.__dataclass_fields__["type"].default for c in
            (m.Hello, m.TurnStart, m.TurnEnd, m.TurnCancel, m.ListenStart, m.ListenEnd, m.HelloOk, m.Mode,
             m.TranscriptPartial, m.TranscriptFinal, m.ReplyText, m.ReplyAudio, m.ReplyDone, m.Notify,
             m.ListeningMode, m.ProgramState, m.TurnActing, m.StreamPlay, m.StreamControl, m.StreamState, m.Error)}
    assert wire - seen == set()


def test_seeded_broken_example_is_caught():
    bad = '```json c2s\n{"type":"turn.start","turn_id":"t1","input":"voice"}\n```'
    (direction, raw), = examples(bad)
    with pytest.raises(m.ProtocolError):
        check(direction, raw)
    wrong_way = '```json s2c\n{"type":"turn.end","turn_id":"t1"}\n```'
    (direction, raw), = examples(wrong_way)
    with pytest.raises(m.ProtocolError):
        check(direction, raw)


def test_spec_states_the_rules_clients_and_servers_rely_on():
    text = SPEC.read_text()
    for needle in ("Client hints only tighten", "never in a URL", "no query string", "Origin", "most restrictive",
                   "hello_timeout_s", "unsupported_protocol", "pcm16le", "16 kHz"):
        assert needle in text, needle


def test_spec_documents_every_close_code_and_error_code():
    text = SPEC.read_text()
    assert all(str(code) in text for code in m.CLOSE_CODES.values())
    assert all(c in text for c in m.ERROR_CODES)
