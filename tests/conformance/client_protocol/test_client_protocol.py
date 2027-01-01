"""Socket-level conformance suite for docs/interfaces/client-protocol.md (version 1).

Extracted from the in-process tests of ``apps/web-client`` (``test_server.py``) and the contract tests: every case
here talks to a real ``ws://`` URL, so any server (the Python mock, a core in another language) can be graded the same way.
Cases that need the stub brain's exact canned replies carry ``@pytest.mark.canned`` (``-m "not canned"`` skips
them for a server with a real brain). Cases that need a fake clock or a hook inside the server (the in-process
transcriber, timer cancellation on disconnect, log capture) have no socket equivalent and stay in the web-client tests.
"""

from __future__ import annotations

import itertools
import json
import re
import time
from pathlib import Path

import pytest
from onmysayso_memory.memory import Privacy
from onmysayso_protocol import messages as m
from websockets.exceptions import InvalidStatus
from privacy_vectors import VECTORS
from ws_client import CAPS, TOKENS, Conn, modes_of, open_ws, other_port_origin, text_of, types

# All tests share the session server fixture and test_no_token_reaches_the_server_log stops it last.
pytestmark = pytest.mark.xdist_group("client_protocol_server")

SPEC = Path(__file__).resolve().parents[3] / "docs" / "interfaces" / "client-protocol.md"
GUEST_MARKER = "Guest mode, I won't remember this. "
DEVICES = ("web-alice", "web-kitchen", "web-kid")
RANK = {mode: i for i, mode in enumerate(m.MODES)}


@pytest.fixture
def connect(url: str, origin: str):
    """``connect(origin=...)`` opens a connection with the allowed page origin by default; all are closed at the end."""
    opened: list[Conn] = []

    def make(origin: str | None = origin, target: str | None = None) -> Conn:
        c = open_ws(target or url, origin=origin)
        opened.append(c)
        return c

    yield make
    for c in opened:
        c.close()


def refused_status(target: str, origin: str | None) -> int:
    """HTTP status of a refused upgrade; the test fails if the upgrade is accepted."""
    try:
        open_ws(target, origin=origin).close()
    except InvalidStatus as e:
        return e.response.status_code
    raise AssertionError("the upgrade should have been refused")


def start_text(c: Conn, turn_id: str, text: str, **extra: object) -> None:
    c.send({"type": "turn.start", "turn_id": turn_id, "input": "text", "text": text} | extra)


def start_audio(c: Conn, turn_id: str, **extra: object) -> None:
    c.send({"type": "turn.start", "turn_id": turn_id, "input": "audio"} | extra)


def audio_turn(c: Conn, turn_id: str, **extra: object) -> list:
    start_audio(c, turn_id, **extra)
    c.send_bytes(b"\0\0" * 100)
    c.send({"type": "turn.end", "turn_id": turn_id})
    return c.until("reply.done")


# ------------------------------------------------------------------------------------- upgrade and handshake


def test_origin_not_on_the_allowlist_is_refused_with_403(url, origin):
    assert refused_status(url, "https://evil.example") == 403
    assert refused_status(url, other_port_origin(origin)) == 403  # right host, wrong port


def test_listed_origin_and_missing_origin_are_accepted(connect):
    assert connect().hello()["type"] == "hello.ok"
    assert connect(origin=None).hello()["type"] == "hello.ok"  # a native client: the token is its only authority


def test_query_string_is_refused_so_a_token_cannot_ride_in_the_url(url, origin):
    assert refused_status(url + "?token=mock-alice-token", origin) == 403
    assert refused_status(url + "?token=mock-alice-token", None) == 403  # also for a native client


def test_only_slash_ws_upgrades(url, origin):
    other = url.rsplit("/ws", 1)[0] + "/other"
    assert 400 <= refused_status(other, origin) < 500


def test_hello_ok_derives_user_guest_child_and_mode_from_the_device(connect):
    seen = {}
    for dev in DEVICES:
        seen[dev] = m.parse_server(json.dumps(connect().hello(dev)))
    assert (seen["web-alice"].user, seen["web-alice"].guest, seen["web-alice"].child) == ("Alice", False, False)
    assert (seen["web-kitchen"].user, seen["web-kitchen"].guest) == (None, True)
    assert (seen["web-kid"].child, seen["web-kid"].mode) == (True, "private")
    assert seen["web-alice"].limits["max_text_chars"] == 2000


def test_client_kind_never_changes_what_the_server_derives(connect):
    results = set()
    for kind in m.CLIENT_KINDS:
        ok = connect().hello("web-kitchen", client_kind=kind)
        results.add((ok["mode"], ok["guest"], ok["child"]))
    assert len(results) == 1


@pytest.mark.parametrize("device,token", [("web-alice", "zz-guess-77"), ("nobody", "mock-alice-token")])
def test_bad_credentials_get_one_fatal_unauthorized_answer_and_4401(connect, device, token):
    c = connect()
    err = c.hello(device, token)
    assert err["type"] == "error" and err["code"] == "unauthorized" and err["fatal"]
    assert token not in str(err) and device not in str(err)
    assert c.recv() == 4401


def test_unknown_device_and_wrong_token_are_indistinguishable(connect):
    out = [connect().hello(device, "wrong") for device in ("web-alice", "nobody")]
    assert out[0] == out[1]


@pytest.mark.parametrize("device,other", [(d, o) for d in DEVICES for o in DEVICES if d != o])
def test_another_devices_valid_token_is_refused_like_a_bad_token(connect, device, other):
    """A token is valid for its own device only: device A's token for device B is the same fatal unauthorized."""
    c = connect()
    err = c.hello(device, TOKENS[other])
    assert isinstance(err, dict) and err["type"] == "error" and err["code"] == "unauthorized" and err["fatal"], err
    assert c.recv() == 4401
    assert err == connect().hello(device, "zz-guess-77")  # same as a bad token
    assert err == connect().hello("nobody", TOKENS[other])  # and as an unknown device


def test_no_hello_in_time_closes_4408(connect):
    c = connect()
    err = c.recv(timeout=9)  # hello_timeout_s is 5
    assert err["code"] == "bad_message" and err["fatal"]
    assert c.recv() == 4408


def test_first_message_must_be_a_hello(connect):
    c = connect()
    c.send({"type": "turn.start", "turn_id": "t1", "input": "audio"})
    err = c.recv()
    assert err["code"] == "bad_message" and err["fatal"] and c.recv() == 4400
    c = connect()
    c.send_bytes(b"\0\0")
    assert c.recv()["fatal"] and c.recv() == 4400


def test_unsupported_protocol_version_is_fatal_4426(connect):
    c = connect()
    err = c.hello(protocol=2)
    assert err["code"] == "unsupported_protocol" and err["fatal"] and c.recv() == 4426


def test_a_second_hello_is_rejected_without_closing(connect):
    c = connect()
    c.hello()
    err = c.hello()
    assert err["code"] == "bad_message" and not err["fatal"]


def expect_reply_to(c: Conn, msg: dict) -> None:
    """What a conforming server answers to each ``c2s`` example of the spec, sent on a fresh connection after hello.

    Silence or a close where a reply is due fails (``Conn.recv`` raises on a timeout and returns an int on a close).
    A spec example with no expectation here fails too, so a new example needs its expected reply written down.
    """
    tid = msg.get("turn_id")
    kind = (msg["type"], msg.get("input"))
    if kind == ("hello", None):
        ok = c.recv()
        assert isinstance(ok, dict) and ok["type"] == "hello.ok" and ok["protocol"] == 1, ok
        assert ok["session"] and ok["mode"] in m.MODES and {"max_text_chars", "max_audio_frame_bytes", "max_turn_audio_s"} <= set(ok["limits"])
    elif kind == ("turn.start", "text"):
        got = c.until("reply.done", timeout=10)
        assert not any(isinstance(x, int) for x in got), f"closed before reply.done: {types(got)}"
        t = types(got)
        assert t.index("mode") < t.index("transcript.final") < t.index("reply.done"), t
        mode = next(x for x in got if isinstance(x, dict) and x["type"] == "mode")
        final = next(x for x in got if isinstance(x, dict) and x["type"] == "transcript.final")
        done = got[-1]
        assert mode["turn_id"] == tid and mode["mode"] == msg.get("privacy_hint", "normal"), mode
        assert final["turn_id"] == tid and final["text"] == msg["text"], final
        assert done["turn_id"] == tid and done["reason"] in ("complete", "cancelled", "error"), done
    elif kind == ("turn.start", "audio"):
        mode = c.recv(timeout=5)
        assert isinstance(mode, dict) and mode["type"] == "mode" and mode["turn_id"] == tid, mode
        assert c.quiet(0.3), "an audio turn is not answered further before turn.end"
    elif kind[0] == "turn.end":  # no such audio turn on a fresh connection
        err = c.recv(timeout=5)
        assert isinstance(err, dict) and err["type"] == "error" and err["code"] == "turn_state", err
        assert not err["fatal"] and err.get("turn_id") == tid, err
    elif kind == ("turn.start", "game_timeout"):  # gateway-only: a plain device is refused without closing
        err = c.recv(timeout=5)
        assert isinstance(err, dict) and err["type"] == "error" and err["code"] == "bad_message" and not err["fatal"], err
        assert err.get("turn_id") == tid, err
    elif kind[0] in ("speaker.identify", "speaker.check", "speaker.remove", "listen.start", "listen.end", "notify.state"):  # gateway-only: a plain device gets what an unknown type gets
        err = c.recv(timeout=5)
        assert isinstance(err, dict) and err["type"] == "error" and err["code"] == "bad_message" and not err["fatal"], err
    elif kind[0] == "stream.state":  # about a stream this connection was never given: ignored, and the connection stays open
        assert c.quiet(0.5), "stream.state is not answered and does not close"
        c.send({"type": "turn.start", "turn_id": "t-after", "input": "text", "text": "hello"})
        assert c.until("reply.done", timeout=10)[-1]["turn_id"] == "t-after"
    elif kind[0] == "turn.cancel":  # nothing to cancel: no reply, and the connection stays open
        assert c.quiet(0.5), "turn.cancel of an unknown turn is not answered and does not close"
    else:
        raise AssertionError(f"no expected reply is written down for the spec example {msg}")


def test_every_spec_example_replayed_gets_the_expected_replies(connect):
    """Each ``json c2s`` block of the spec is sent as is (the hello gets real credentials) and answered as expected."""
    examples = re.findall(r"```json c2s\n(.*?)\n```", SPEC.read_text(), re.S)
    assert len(examples) >= 5
    for raw in examples:
        c = connect()
        msg = json.loads(raw)
        if msg["type"] != "hello":
            assert c.hello()["type"] == "hello.ok"
        else:
            msg |= {"device_id": "web-alice", "token": TOKENS["web-alice"]}
        c.send(msg)
        expect_reply_to(c, msg)


# ------------------------------------------------------------------------------------------------ text turns


@pytest.mark.canned
def test_text_turn_echoes_transcript_streams_reply_and_audio(connect):
    c = connect()
    c.hello()
    start_text(c, "t1", "hello there")
    msgs = c.until("reply.done")
    assert types(msgs)[:2] == ["mode", "transcript.final"]
    assert msgs[1]["text"] == "hello there"
    assert text_of(msgs) == 'Mock reply: I heard "hello there". Nothing was sent anywhere.'
    seqs = [x["seq"] for x in msgs if isinstance(x, dict) and x["type"] == "reply.text"]
    assert seqs == list(range(len(seqs)))
    i = types(msgs).index("reply.audio")
    assert msgs[i]["sample_rate"] == 24000 and msgs[i]["format"] == "pcm16le"
    pcm = b"".join(x for x in msgs if isinstance(x, bytes))
    assert len(pcm) == 24000 and len(pcm) % 2 == 0 and any(pcm)
    assert msgs[-1] == {"type": "reply.done", "turn_id": "t1", "reason": "complete"}


def test_a_client_without_audio_out_gets_text_only(connect):
    c = connect()
    c.hello(caps={})
    start_text(c, "t1", "hi")
    msgs = c.until("reply.done")
    assert "reply.audio" not in types(msgs) and not any(isinstance(x, bytes) for x in msgs)


@pytest.mark.canned
def test_every_server_message_parses_with_the_protocol_library(connect, request):
    c = connect()
    c.hello()
    start_text(c, "t1", "set a timer for 1 minute")
    msgs = c.until("reply.done") + c.until("notify", timeout=max(15.0, request.config.getoption("--timer-wait")))
    assert "notify" in types(msgs)
    for x in msgs:
        if isinstance(x, dict):
            m.parse_server(json.dumps(x))


@pytest.mark.canned
def test_guest_replies_carry_the_marker(connect):
    c = connect()
    c.hello("web-kitchen")
    start_text(c, "t1", "hi")
    assert text_of(c.until("reply.done")).startswith(GUEST_MARKER)
    c = connect()
    c.hello("web-alice")
    start_text(c, "t1", "hi")
    assert GUEST_MARKER not in text_of(c.until("reply.done"))


# ------------------------------------------------------------------------------------------------ audio turns


@pytest.mark.canned
def test_audio_turn_with_a_few_frames_gets_partials_final_and_reply(connect):
    c = connect()
    c.hello()
    start_audio(c, "a1")
    assert c.recv()["type"] == "mode"
    for _ in range(3):
        c.send_bytes(b"\x01\x00" * 4000)  # 8000 bytes = 250 ms
    c.send({"type": "turn.end", "turn_id": "a1"})
    msgs = c.until("reply.done")
    partials = [x["text"] for x in msgs if isinstance(x, dict) and x["type"] == "transcript.partial"]
    assert partials == ["canned", "canned transcript", "canned transcript of"]
    final = next(x for x in msgs if isinstance(x, dict) and x["type"] == "transcript.final")
    assert final["text"] == "canned transcript of 0.8 seconds of audio"
    assert "reply.audio" in types(msgs) and msgs[-1]["reason"] == "complete"


def test_audio_turn_without_frames_reports_no_audio(connect):
    c = connect()
    c.hello()
    start_audio(c, "a1")
    c.recv()
    c.send({"type": "turn.end", "turn_id": "a1"})
    err = c.recv()
    assert err["code"] == "no_audio" and not err["fatal"]
    assert c.recv()["reason"] == "error"


def test_audio_outside_a_turn_and_odd_frames_are_non_fatal_errors(connect):
    c = connect()
    c.hello()
    c.send_bytes(b"\0\0")
    assert c.recv()["code"] == "turn_state"
    start_audio(c, "a1")
    c.recv()
    c.send_bytes(b"\0\0\0")
    assert c.recv()["code"] == "bad_message"
    c.send({"type": "turn.end", "turn_id": "nope"})
    assert c.recv()["code"] == "turn_state"


def test_a_peer_that_only_sends_stray_frames_is_cut_off_fatally(connect):
    c = connect()
    c.hello()
    for _ in range(120):  # non-fatal errors are rate limited too: a peer that only errs is cut off
        c.send_bytes(b"\0\0")
    msgs = c.drain()
    errors = [x for x in msgs if isinstance(x, dict) and x["type"] == "error"]
    assert errors[-1]["code"] == "rate_limited" and errors[-1]["fatal"] and msgs[-1] == 4429
    assert sum(1 for x in errors if x["code"] == "turn_state") >= 30


def test_audio_turn_hint_tightens_through_the_whole_turn(connect):
    c = connect()
    c.hello("web-alice")
    msgs = audio_turn(c, "a1", privacy_hint="private")
    modes = [x["mode"] for x in modes_of(msgs)]
    assert modes[0] == "private" and modes[-1] == "private"  # first message and the last word agree
    c = connect()
    c.hello("web-alice")
    msgs = audio_turn(c, "a1", privacy_hint="guest")
    assert modes_of(msgs)[-1]["guest"] is True and text_of(msgs).startswith(GUEST_MARKER)


def test_audio_turn_loosening_hint_and_invented_fields_are_ignored(connect):
    for hint in ("normal", None):
        c = connect()
        c.hello("web-kid")
        msgs = audio_turn(c, "a1", **({"privacy_hint": hint} if hint else {}))
        assert {(x["mode"], x["child"]) for x in modes_of(msgs)} == {("private", True)}
    c = connect()
    c.hello("web-alice")
    msgs = audio_turn(c, "a1", privacy_hint="normal", mode="normal", guest=False)
    assert {x["mode"] for x in modes_of(msgs)} == {"normal"} and modes_of(msgs)[-1]["guest"] is False


@pytest.mark.slow
def test_audio_turn_cap_ends_the_turn_and_drops_later_frames_quietly(connect):
    """60 s of audio at 2.5x real time (under the sustained upload limit): about 24 s of wall clock."""
    c = connect()
    c.hello()
    start_audio(c, "a1")
    c.recv()
    frame, sent, start = b"\0\0" * 1600, 0, time.monotonic()  # 100 ms of audio per frame
    err = None
    while err is None:
        c.send_bytes(frame)
        sent += len(frame)
        time.sleep(0.04)
        try:
            ev = c.ws.recv(timeout=0)
        except TimeoutError:
            continue
        ev = json.loads(ev) if isinstance(ev, str) else None
        err = ev if ev and ev["type"] == "error" else None  # partial transcripts arrive meanwhile
        assert sent <= 60 * 32000 * 1.1, "the cap never fired"
    assert err["code"] == "too_large" and not err["fatal"] and time.monotonic() - start > 10
    c.until("reply.done")
    # Refusing a gateway-only request must not discard the capped turn's grace period.
    c.send({"type": "turn.start", "turn_id": "g1", "input": "game_timeout",
            "speaker": {"account": "@alice:example.org"}})
    err = c.recv()
    assert err["code"] == "bad_message" and not err["fatal"] and err.get("turn_id") == "g1"
    c.send_bytes(b"\0\0" * 100)
    c.send({"type": "turn.end", "turn_id": "a1"})
    assert c.quiet()


# ----------------------------------------------------------------------------------------- turn control


def test_second_turn_while_busy_is_refused_and_cancel_frees_the_connection(connect):
    c = connect()
    c.hello()
    start_audio(c, "a1")
    c.recv()
    start_text(c, "t2", "hi")
    err = c.recv()
    assert err["code"] == "busy" and not err["fatal"] and err["turn_id"] == "t2"
    c.send({"type": "turn.cancel"})
    assert c.recv() == {"type": "reply.done", "turn_id": "a1", "reason": "cancelled"}
    start_text(c, "t3", "hi")
    assert text_of(c.until("reply.done"))


@pytest.mark.canned
def test_cancel_stops_a_streaming_reply(connect):
    c = connect()
    c.hello()
    start_text(c, "t1", "tell me a long story")
    c.until("reply.text")
    c.send({"type": "turn.cancel", "turn_id": "t1"})
    msgs = c.until("reply.done")
    # A reply that already finished wins the race; then there is nothing to cancel and the server stays quiet.
    assert msgs[-1]["reason"] in ("cancelled", "complete")
    if msgs[-1]["reason"] == "cancelled":
        assert c.quiet(0.5)  # nothing more for that turn, and no audio


def test_finished_reply_frees_the_connection_for_an_immediate_next_turn(connect):
    c = connect()
    c.hello()
    for i in range(3):
        start_text(c, f"t{i}", "hi")
        assert c.until("reply.done")[-1]["reason"] == "complete"


def test_malformed_message_after_hello_is_a_non_fatal_error(connect):
    c = connect()
    c.hello()
    c.send_text("{not json")
    err = c.recv()
    assert err["code"] == "bad_message" and not err["fatal"]
    start_text(c, "t1", "hi")
    c.until("reply.done")


def test_unknown_client_message_type_is_bad_message(connect):
    c = connect()
    c.hello()
    c.send({"type": "turn.rewind", "turn_id": "t1"})
    err = c.recv()
    assert err["code"] == "bad_message" and not err["fatal"]


DUP_HELLO = ('{"type":"hello","protocol":1,"device_id":"web-alice","token":"mock-alice-token","token":"x",'
             '"client_kind":"web"}')


def test_duplicate_json_keys_in_the_first_message_are_a_fatal_bad_message(connect):
    """One rule, no "first wins" or "last wins": a repeated key anywhere makes the message invalid."""
    c = connect()
    c.send_text(DUP_HELLO)
    err = c.recv()
    assert err["code"] == "bad_message" and err["fatal"] and c.recv() == 4400


@pytest.mark.parametrize("raw", [
    '{"type":"turn.start","turn_id":"t1","turn_id":"t2","input":"text","text":"hi"}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","text":"bye"}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","privacy_hint":"normal","privacy_hint":"private"}',
    '{"type":"turn.start","type":"turn.cancel","turn_id":"t1","input":"text","text":"hi"}',
    '{"type":"turn.cancel","extra":{"a":1,"a":2}}',  # nested, in a field the server otherwise ignores
])
def test_duplicate_json_keys_after_hello_are_a_non_fatal_bad_message_and_start_nothing(connect, raw):
    c = connect()
    c.hello()
    c.send_text(raw)
    err = c.recv()
    assert err["code"] == "bad_message" and not err["fatal"]
    assert c.quiet(0.3)  # no turn was started by either copy
    start_text(c, "t9", "hi")
    assert c.until("reply.done")[-1]["reason"] == "complete"


def test_deeply_nested_json_is_a_non_fatal_bad_message_not_a_crash(connect):
    c = connect()
    c.hello()
    c.send_text("[" * 6000 + "]" * 6000)  # under the 16 KiB frame limit
    err = c.recv()
    assert err["code"] == "bad_message" and not err["fatal"]
    # Depth the parser tolerates is the server's business; it must reject or ignore this, never die or hang.
    c.send_text('{"type":"turn.cancel","extra":' + "[" * 8000 + "]" * 8000 + "}")
    start_text(c, "t1", "hi")
    msgs = c.until("reply.done")
    assert msgs[-1]["reason"] == "complete"
    assert all(not x.get("fatal") for x in msgs if isinstance(x, dict) and x["type"] == "error")


def test_unknown_fields_are_ignored_by_the_server(connect):
    c = connect()
    c.hello(future_field={"x": 1})
    start_text(c, "t1", "hi", brand_new="field")
    assert c.until("reply.done")[-1]["reason"] == "complete"


# ----------------------------------------------------------------------------------------------- privacy


def test_hint_tightens_and_shows_in_the_mode_message(connect):
    c = connect()
    c.hello()
    start_text(c, "t1", "hi", privacy_hint="private")
    mode = modes_of(c.until("reply.done"))[0]
    assert (mode["mode"], mode["guest"], mode["child"]) == ("private", False, False)


def test_a_client_trying_to_loosen_changes_nothing(connect):
    c = connect()
    assert c.hello("web-kid")["mode"] == "private"  # device default: private, child
    start_text(c, "t1", "hi", privacy_hint="normal", mode="normal", guest=False, child=False)
    mode = modes_of(c.until("reply.done"))[0]
    assert (mode["mode"], mode["child"]) == ("private", True)
    c = connect()
    c.hello("web-kitchen")  # shared device: guest stays guest whatever the client says
    start_text(c, "t1", "hi", privacy_hint="normal", guest=False)
    assert modes_of(c.until("reply.done"))[0]["guest"] is True


@pytest.mark.canned
def test_guest_hint_marks_a_personal_device_turn_as_guest(connect):
    c = connect()
    c.hello()
    start_text(c, "t1", "hi", privacy_hint="guest")
    msgs = c.until("reply.done")
    assert modes_of(msgs)[0]["guest"] is True and text_of(msgs).startswith(GUEST_MARKER)


def test_spoken_phrase_tightens_after_the_final_transcript_and_the_mode_is_resent(connect):
    c = connect()
    c.hello()
    start_text(c, "t1", "this is off the record")
    modes = modes_of(c.until("reply.done"))
    assert [x["mode"] for x in modes] == ["normal", "off_the_record"]


@pytest.mark.parametrize("said,mode", [
    ("\u201coff the record\u201d", "off_the_record"),   # curly quotes
    ("off the record\u2026", "off_the_record"),         # ellipsis
    ("it is private\u2014please", "private"),           # em dash
    ("keep\u00a0this\u00a0private", "private"),         # no-break spaces
    ("\u00abprivate\u00bb", "private"),                 # guillemets
])
def test_unicode_punctuation_next_to_a_spoken_phrase_still_tightens(connect, said, mode):
    """Keyboards on phones produce these; a phrase hidden by a curly quote must not lose its privacy mode."""
    c = connect()
    c.hello()
    start_text(c, "t1", said)
    assert modes_of(c.until("reply.done"))[-1]["mode"] == mode


@pytest.mark.parametrize("text", VECTORS, ids=[ascii(v) for v in VECTORS])
def test_server_names_the_same_spoken_mode_as_the_python_policy(connect, text):
    """The shared vector list (privacy_vectors.py): the server's spoken-phrase mode equals `Privacy.phrase_mode`."""
    expected = Privacy().phrase_mode(text)
    c = connect()
    c.hello()  # web-alice: a normal device, so the final mode is the phrase's mode
    start_text(c, "t1", text)
    assert modes_of(c.until("reply.done"))[-1]["mode"] == expected


PHRASES = {"normal": "hi", "private": "keep this private", "off_the_record": "off the record"}


@pytest.mark.parametrize("device,hint,phrase", list(itertools.product(DEVICES, (None, *m.HINTS), PHRASES)))
def test_final_mode_is_the_most_restrictive_input_and_flags_come_from_the_device(connect, device, hint, phrase):
    c = connect()
    base = c.hello(device)  # the device's own state, as the server derived it
    start_text(c, "t1", PHRASES[phrase], **({"privacy_hint": hint} if hint else {}))
    last = modes_of(c.until("reply.done"))[-1]
    hint_mode = hint if hint in m.MODES else "normal"
    expected = max(base["mode"], hint_mode, phrase, key=RANK.__getitem__)
    assert last["mode"] == expected
    assert RANK[last["mode"]] >= RANK[base["mode"]]  # never below what the device alone says
    lowered = hint in ("guest", *m.SPEAKER_LIMITS)  # a speaker limit from a non-gateway device asks for less
    assert last["guest"] == (base["guest"] or lowered) and last["child"] == base["child"]


# ---------------------------------------------------------------------------------------------- notify


@pytest.mark.canned
def test_timer_fires_a_notify_after_the_reply(connect, request):
    c = connect()
    c.hello()
    start_text(c, "t1", "set a timer for 2 minutes")
    msgs = c.until("reply.done")
    assert text_of(msgs) == "Timer set for 2 minutes."
    note = c.recv(timeout=request.config.getoption("--timer-wait"))
    assert note == {"type": "notify", "kind": "timer", "notify_id": "n-1", "duration_s": 120,
                    "text": "Your 2 minutes timer is done."}


@pytest.mark.canned
def test_a_timer_the_protocol_would_reject_is_not_set(connect):
    c = connect()
    c.hello()
    start_text(c, "t1", "timer for 9999 hours")
    msgs = c.until("reply.done")
    assert "Timer set" not in text_of(msgs) and c.quiet(0.3)


# ----------------------------------------------------------------------------------------------- limits


def test_oversize_audio_frame_is_fatal_too_large_1009(connect):
    c = connect()
    c.hello()
    start_audio(c, "a1")
    c.recv()
    c.send_bytes(b"\0" * 65538)
    err = c.recv()
    assert err["code"] == "too_large" and err["fatal"] and c.recv() == 1009


def test_oversize_text_frame_is_fatal_too_large_1009(connect):
    c = connect()
    c.hello()
    c.send_text(" " * 16385 + '{"type":"turn.cancel"}')
    assert c.recv()["code"] == "too_large" and c.recv() == 1009


def test_text_over_max_text_chars_is_a_non_fatal_bad_message(connect):
    c = connect()
    c.hello()
    start_text(c, "t1", "x" * 2001)
    err = c.recv()
    assert err["code"] == "bad_message" and not err["fatal"]


def test_control_message_flood_is_rate_limited_4429(connect):
    c = connect()
    c.hello()
    for _ in range(150):  # burst is 2x20 per second; a loopback client sends these in a few milliseconds
        c.send({"type": "turn.cancel"})
    msgs = c.drain()
    err = next(x for x in msgs if isinstance(x, dict) and x["type"] == "error")
    assert err["code"] == "rate_limited" and err["fatal"] and msgs[-1] == 4429


def test_audio_faster_than_the_sustained_rate_is_rate_limited_4429(connect):
    c = connect()
    c.hello()
    start_audio(c, "a1")
    c.recv()
    for _ in range(8):  # the bucket holds 2 s = 192000 bytes; 8 frames of 64000 bytes in a burst overflow it
        c.send_bytes(b"\0" * 64000)
    msgs = c.until("error")
    assert msgs[-1]["code"] == "rate_limited" and c.recv() == 4429


def test_real_time_audio_is_never_rate_limited(connect):
    c = connect()
    c.hello()
    start_audio(c, "a1")
    c.recv()
    for _ in range(100):  # 20 ms frames at real time for 2 s
        c.send_bytes(b"\0" * 640)
        time.sleep(0.02)
    c.send({"type": "turn.end", "turn_id": "a1"})
    msgs = c.until("reply.done")
    assert not [x for x in msgs if isinstance(x, dict) and x["type"] == "error"]


# --------------------------------------------------------------------------------------------- secrets


@pytest.mark.stops_server
def test_no_token_reaches_the_server_log(connect, server):
    """Send good and bad tokens, stop the server so buffered output is flushed, then scan its whole log.

    The server must log at its most verbose level (DEBUG/INFO, stdout and stderr in the file); an empty log fails,
    because then the scan proves nothing. A server the suite did not start is not stopped: its log must be synced.
    """
    if not server["log"]:
        pytest.skip("no --server-log given")
    for dev, token in (("web-alice", TOKENS["web-alice"]), ("web-alice", "guess-token-123"), ("zed", "other-secret")):
        connect().hello(dev, token)
    c = connect()
    c.hello()
    start_text(c, "t1", "hi")
    c.until("reply.done")
    time.sleep(0.2)
    server["stop"]()
    logged = Path(server["log"]).read_text(errors="replace")
    assert logged.strip(), "the server log is empty: run the server at its most verbose log level into the file"
    for secret in (*TOKENS.values(), "guess-token-123", "other-secret"):
        assert secret not in logged, "a token reached the server log"


def test_error_messages_never_carry_the_offending_payload(connect):
    c = connect()
    c.hello()
    c.send_text('{"type":"turn.start","turn_id":"t1","input":"voice","secret":"hunter2-payload"}')
    err = c.recv()
    assert err["code"] == "bad_message" and "hunter2-payload" not in json.dumps(err)


def test_caps_fixture_matches_the_spec_example():
    assert CAPS["audio_out"] == ["pcm16le"]
