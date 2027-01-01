"""The mock server speaks the protocol: handshake and auth, text and audio turns, privacy (hints only tighten),
notify, limits. Everything runs in-process against the ASGI app; no sockets, no mic, no speaker."""

import asyncio
import itertools
import json
import logging

import pytest
from onmysayso_memory.memory import most_restrictive
from onmysayso_protocol import messages as m
from web_client import mock_brain
from web_client.devices import mock_devices
from web_client.server import create_app
from ws_harness import Session, fast_config, run, text_of, types

ORIGIN = [(b"origin", b"http://localhost:8765")]


def go(coro_fn):
    return run(coro_fn())


# ------------------------------------------------------------------------------------- upgrade and handshake


def test_origin_not_on_the_allowlist_is_refused_before_accept():
    async def case():
        async with Session(headers=[(b"origin", b"https://evil.example")]) as s:
            assert not s.accepted and s.closed == 1008
        async with Session(headers=[(b"origin", b"http://localhost:9999")]) as s:  # right host, wrong port
            assert not s.accepted
    go(case)


def test_listed_origin_and_missing_origin_are_accepted():
    async def case():
        async with Session(headers=ORIGIN) as s:
            assert s.accepted
        async with Session() as s:  # a native client sends no Origin; the token is its only authority
            assert s.accepted
    go(case)


def test_query_string_is_refused_so_a_token_cannot_ride_in_the_url():
    async def case():
        async with Session(headers=ORIGIN, query=b"token=mock-alice-token") as s:
            assert not s.accepted and s.closed == 1008
        async with Session(headers=ORIGIN, path="/other") as s:
            assert not s.accepted
    go(case)


def test_hello_ok_derives_user_guest_child_and_mode_from_the_device():
    async def case():
        seen = {}
        for dev in ("web-alice", "web-kitchen", "web-kid"):
            async with Session() as s:
                seen[dev] = m.parse_server(json.dumps(await s.hello(dev)))
        assert (seen["web-alice"].user, seen["web-alice"].guest, seen["web-alice"].child) == ("Alice", False, False)
        assert (seen["web-kitchen"].user, seen["web-kitchen"].guest) == (None, True)
        assert (seen["web-kid"].child, seen["web-kid"].mode) == (True, "private")
        assert seen["web-alice"].limits["max_text_chars"] == 2000
    go(case)


def test_client_kind_never_changes_what_the_server_derives():
    async def case():
        results = set()
        for kind in m.CLIENT_KINDS:
            async with Session() as s:
                ok = await s.hello("web-kitchen", client_kind=kind)
                results.add((ok["mode"], ok["guest"], ok["child"]))
        assert len(results) == 1
    go(case)


@pytest.mark.parametrize("device,token", [("web-alice", "zz-guess-77"), ("nobody", "mock-alice-token")])
def test_bad_credentials_get_one_fatal_unauthorized_answer_and_4401(device, token):
    async def case():
        async with Session() as s:
            err = await s.hello(device, token)
            assert err["type"] == "error" and err["code"] == "unauthorized" and err["fatal"]
            assert token not in str(err) and device not in str(err)
            assert await s.recv() == 4401
    go(case)


def test_unknown_device_and_wrong_token_are_indistinguishable():
    async def case():
        out = []
        for device, token in (("web-alice", "wrong"), ("nobody", "wrong")):
            async with Session() as s:
                out.append(await s.hello(device, token))
        assert out[0] == out[1]
    go(case)


def test_no_hello_in_time_closes_4408():
    async def case():
        async with Session(fast_config(hello_timeout_s=0.05)) as s:
            err = await s.recv()
            assert err["code"] == "bad_message" and err["fatal"]
            assert await s.recv() == 4408
    go(case)


def test_first_message_must_be_a_hello():
    async def case():
        async with Session() as s:
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "audio"})
            err = await s.recv()
            assert err["code"] == "bad_message" and err["fatal"] and await s.recv() == 4400
        async with Session() as s:
            await s.send_bytes(b"\0\0")
            assert (await s.recv())["fatal"] and await s.recv() == 4400
    go(case)


def test_unsupported_protocol_version_is_fatal_4426():
    async def case():
        async with Session() as s:
            err = await s.hello(protocol=2)
            assert err["code"] == "unsupported_protocol" and err["fatal"] and await s.recv() == 4426
    go(case)


def test_a_second_hello_is_rejected_without_closing():
    async def case():
        async with Session() as s:
            await s.hello()
            err = await s.hello()
            assert err["code"] == "bad_message" and not err["fatal"]
    go(case)


# ------------------------------------------------------------------------------------------------ text turns


def test_text_turn_echoes_transcript_streams_reply_and_audio():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hello there"})
            msgs = await s.until("reply.done")
            assert types(msgs)[:2] == ["mode", "transcript.final"]
            assert msgs[1]["text"] == "hello there"
            assert text_of(msgs) == 'Mock reply: I heard "hello there". Nothing was sent anywhere.'
            assert [x["seq"] for x in msgs if isinstance(x, dict) and x["type"] == "reply.text"] == \
                list(range(sum(1 for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")))
            i = types(msgs).index("reply.audio")
            assert msgs[i]["sample_rate"] == 24000 and msgs[i]["format"] == "pcm16le"
            pcm = b"".join(x for x in msgs if isinstance(x, bytes))
            assert len(pcm) == 24000 and pcm == mock_brain.tone_pcm() and len(pcm) % 2 == 0
            assert msgs[-1] == {"type": "reply.done", "turn_id": "t1", "reason": "complete"}
    go(case)


def test_a_client_without_audio_out_gets_text_only():
    async def case():
        async with Session() as s:
            await s.hello(caps={})
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            msgs = await s.until("reply.done")
            assert "reply.audio" not in types(msgs) and not any(isinstance(x, bytes) for x in msgs)
    go(case)


def test_every_server_message_parses_with_the_protocol_library():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "set a timer for a minute"})
            msgs = await s.until("notify")
            for x in msgs:
                if isinstance(x, dict):
                    m.parse_server(json.dumps(x))
    go(case)


def test_guest_replies_carry_the_marker():
    async def case():
        async with Session() as s:
            await s.hello("web-kitchen")
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            assert text_of(await s.until("reply.done")).startswith(mock_brain.GUEST_MARKER)
        async with Session() as s:
            await s.hello("web-alice")
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            assert mock_brain.GUEST_MARKER not in text_of(await s.until("reply.done"))
    go(case)


# ------------------------------------------------------------------------------------------------ audio turns


def test_audio_turn_with_a_few_frames_gets_partials_final_and_reply():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            assert (await s.recv())["type"] == "mode"
            for _ in range(3):
                await s.send_bytes(b"\x01\x00" * 4000)  # 8000 bytes = 250 ms
            await s.send({"type": "turn.end", "turn_id": "a1"})
            msgs = await s.until("reply.done")
            partials = [x["text"] for x in msgs if isinstance(x, dict) and x["type"] == "transcript.partial"]
            assert partials == ["canned", "canned transcript", "canned transcript of"]
            final = next(x for x in msgs if isinstance(x, dict) and x["type"] == "transcript.final")
            assert final["text"] == "canned transcript of 0.8 seconds of audio"
            assert "reply.audio" in types(msgs) and msgs[-1]["reason"] == "complete"
    go(case)


def test_audio_turn_without_frames_reports_no_audio():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.recv()
            await s.send({"type": "turn.end", "turn_id": "a1"})
            err = await s.recv()
            assert err["code"] == "no_audio" and not err["fatal"]
            assert (await s.recv())["reason"] == "error"
    go(case)


def test_audio_outside_a_turn_and_odd_frames_are_non_fatal_errors():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send_bytes(b"\0\0")
            assert (await s.recv())["code"] == "turn_state"
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.recv()
            await s.send_bytes(b"\0\0\0")
            assert (await s.recv())["code"] == "bad_message"
            await s.send({"type": "turn.end", "turn_id": "nope"})
            assert (await s.recv())["code"] == "turn_state"
    go(case)


def test_a_peer_that_only_sends_stray_frames_is_cut_off_fatally():
    async def case():
        clock = [0.0]
        async with Session(fast_config(clock=lambda: clock[0])) as s:
            await s.hello()
            for _ in range(41):  # burst of 40 errors, frozen clock, then the 41st is refused
                await s.send_bytes(b"\0\0")
            msgs = await s.until("error")
            while not (isinstance(msgs[-1], dict) and msgs[-1].get("fatal")):
                msgs += await s.until("error")
            assert msgs[-1]["code"] == "rate_limited" and await s.recv() == 4429
            assert sum(1 for x in msgs if isinstance(x, dict) and x["code"] == "turn_state") == 40
    go(case)


def audio_turn(hint=None, phrase="hello"):
    async def case():
        async with Session(fast_config(transcriber=lambda n: phrase)) as s:
            await s.hello("web-kid")
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"} | ({"privacy_hint": hint} if hint else {}))
            await s.send_bytes(b"\0\0" * 100)
            await s.send({"type": "turn.end", "turn_id": "a1"})
            return await s.until("reply.done")
    return go(case)


def alice_audio(hint, phrase="hello", extra=None):
    async def case():
        async with Session(fast_config(transcriber=lambda n: phrase)) as s:
            await s.hello("web-alice")
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio", "privacy_hint": hint} | (extra or {}))
            await s.send_bytes(b"\0\0" * 100)
            await s.send({"type": "turn.end", "turn_id": "a1"})
            return await s.until("reply.done")
    return go(case)


def test_audio_turn_hint_tightens_through_the_whole_turn():
    msgs = alice_audio("private")
    modes = [x["mode"] for x in mode_of(msgs)]
    assert modes[0] == "private" and modes[-1] == "private"  # first message and the last word agree
    msgs = alice_audio("guest")
    assert mode_of(msgs)[-1]["guest"] is True and text_of(msgs).startswith(mock_brain.GUEST_MARKER)


def test_audio_turn_loosening_hint_and_invented_fields_are_ignored():
    for hint in ("normal", None):
        msgs = audio_turn(hint)
        assert {(x["mode"], x["child"]) for x in mode_of(msgs)} == {("private", True)}
    msgs = alice_audio("normal", extra={"mode": "normal", "guest": False})
    assert {x["mode"] for x in mode_of(msgs)} == {"normal"} and mode_of(msgs)[-1]["guest"] is False


def test_audio_turn_hint_and_spoken_phrase_take_the_stricter():
    assert mode_of(alice_audio("private", phrase="off the record"))[-1]["mode"] == "off_the_record"
    assert mode_of(alice_audio("off_the_record", phrase="keep this private"))[-1]["mode"] == "off_the_record"


def test_audio_turn_cap_ends_the_turn_and_drops_later_frames_quietly():
    async def case():
        limits = fast_config().limits | {"max_turn_audio_s": 0.05}  # 1600 bytes
        async with Session(fast_config(limits=limits)) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.recv()
            await s.send_bytes(b"\0\0" * 1000)
            err = await s.recv()
            assert err["code"] == "too_large" and not err["fatal"]
            await s.until("reply.done")
            await s.send_bytes(b"\0\0" * 100)
            await s.send({"type": "turn.end", "turn_id": "a1"})
            assert await s.quiet()
    go(case)


# ----------------------------------------------------------------------------------------- turn control


def test_second_turn_while_busy_is_refused_and_cancel_frees_the_connection():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.recv()
            await s.send({"type": "turn.start", "turn_id": "t2", "input": "text", "text": "hi"})
            err = await s.recv()
            assert err["code"] == "busy" and not err["fatal"] and err["turn_id"] == "t2"
            await s.send({"type": "turn.cancel"})
            assert await s.recv() == {"type": "reply.done", "turn_id": "a1", "reason": "cancelled"}
            await s.send({"type": "turn.start", "turn_id": "t3", "input": "text", "text": "hi"})
            assert text_of(await s.until("reply.done"))
    go(case)


def test_cancel_stops_a_streaming_reply():
    async def case():
        async with Session(fast_config(delay_s=0.05)) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "tell me a long story"})
            await s.until("reply.text")
            await s.send({"type": "turn.cancel", "turn_id": "t1"})
            msgs = await s.until("reply.done")
            assert msgs[-1]["reason"] == "cancelled"
            assert await s.quiet(0.2)  # nothing more for that turn, and no audio
    go(case)


def test_finished_reply_frees_the_connection_for_an_immediate_next_turn():
    async def case():
        async with Session() as s:
            await s.hello()
            for i in range(3):
                await s.send({"type": "turn.start", "turn_id": f"t{i}", "input": "text", "text": "hi"})
                assert (await s.until("reply.done"))[-1]["reason"] == "complete"
    go(case)


def test_malformed_message_after_hello_is_a_non_fatal_error():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send_text("{not json")
            err = await s.recv()
            assert err["code"] == "bad_message" and not err["fatal"]
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            await s.until("reply.done")
    go(case)


# ----------------------------------------------------------------------------------------------- privacy


def mode_of(first_msgs):
    return [x for x in first_msgs if isinstance(x, dict) and x["type"] == "mode"]


def test_hint_tightens_and_shows_in_the_mode_message():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi",
                          "privacy_hint": "private"})
            mode = mode_of(await s.until("reply.done"))[0]
            assert (mode["mode"], mode["guest"], mode["child"]) == ("private", False, False)
    go(case)


def test_a_client_trying_to_loosen_changes_nothing():
    async def case():
        async with Session() as s:
            ok = await s.hello("web-kid")  # device default: private, child
            assert ok["mode"] == "private"
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi",
                          "privacy_hint": "normal", "mode": "normal", "guest": False, "child": False})
            mode = mode_of(await s.until("reply.done"))[0]
            assert (mode["mode"], mode["child"]) == ("private", True)
        async with Session() as s:
            await s.hello("web-kitchen")  # shared device: guest stays guest whatever the client says
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi",
                          "privacy_hint": "normal", "guest": False})
            assert mode_of(await s.until("reply.done"))[0]["guest"] is True
    go(case)


def test_guest_hint_marks_a_personal_device_turn_as_guest():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi",
                          "privacy_hint": "guest"})
            msgs = await s.until("reply.done")
            assert mode_of(msgs)[0]["guest"] is True and text_of(msgs).startswith(mock_brain.GUEST_MARKER)
    go(case)


def test_spoken_phrase_tightens_after_the_final_transcript():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "this is off the record"})
            modes = mode_of(await s.until("reply.done"))
            assert [x["mode"] for x in modes] == ["normal", "off_the_record"]
        cfg = fast_config(transcriber=lambda n: "keep this private please")  # an audio turn: the phrase is heard
        async with Session(cfg) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.send_bytes(b"\0\0" * 100)
            await s.send({"type": "turn.end", "turn_id": "a1"})
            assert [x["mode"] for x in mode_of(await s.until("reply.done"))] == ["normal", "private"]
    go(case)


DEVICES = ("web-alice", "web-kitchen", "web-kid")
PHRASES = {"normal": "hi", "private": "keep this private", "off_the_record": "off the record"}


@pytest.mark.parametrize("device,hint,phrase", list(itertools.product(DEVICES, (None, *m.HINTS), PHRASES)))
def test_final_mode_is_the_most_restrictive_input_and_flags_come_from_the_device(device, hint, phrase):
    async def case():
        dev = mock_devices()[device]
        async with Session() as s:
            await s.hello(device)
            turn = {"type": "turn.start", "turn_id": "t1", "input": "text", "text": PHRASES[phrase]}
            await s.send(turn | ({"privacy_hint": hint} if hint else {}))
            last = mode_of(await s.until("reply.done"))[-1]
        hint_mode = hint if hint in m.MODES else "normal"
        assert last["mode"] == most_restrictive(dev.default_mode, hint_mode, phrase)
        assert last["mode"] != "normal" or (dev.default_mode, hint_mode, phrase) == ("normal",) * 3
        lowered = hint in ("guest", *m.SPEAKER_LIMITS)  # a speaker limit from a non-gateway device asks for less
        assert last["guest"] == (dev.guest or lowered) and last["child"] == dev.child
    go(case)


# ---------------------------------------------------------------------------------------------- notify


def test_timer_fires_a_scaled_notify_after_the_reply():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "set a timer for 2 minutes"})
            msgs = await s.until("reply.done")
            assert text_of(msgs) == "Timer set for 2 minutes."
            note = await s.recv()
            assert note == {"type": "notify", "kind": "timer", "notify_id": "n-1", "duration_s": 120,
                            "text": "Your 2 minutes timer is done."}
    go(case)


def test_pending_timer_is_cancelled_when_the_client_leaves():
    async def case():
        cfg = fast_config(time_scale=1.0)  # a 1 second timer really takes a second
        async with Session(cfg) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "timer for 1 second"})
            await s.until("reply.done")
        await asyncio.sleep(0.05)
        assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    go(case)


def test_mock_never_emits_a_notify_the_protocol_rejects():
    assert mock_brain.timer_request("timer for 9999 hours") is None
    assert mock_brain.timer_request("timer for 24 hours") == (86400, "24 hours")

    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "timer for 9999 hours"})
            msgs = await s.until("reply.done")
            assert "Timer set" not in text_of(msgs) and await s.quiet(0.1)
    go(case)


def test_timer_phrases():
    assert mock_brain.timer_request("set a timer for 2 minutes") == (120, "2 minutes")
    assert mock_brain.timer_request("Timer for an hour") == (3600, "1 hour")
    assert mock_brain.timer_request("timer for 1 second") == (1, "1 second")
    assert mock_brain.timer_request("what time is it") is None


# ----------------------------------------------------------------------------------------------- limits


def test_oversize_audio_frame_is_fatal_too_large_1009():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.recv()
            await s.send_bytes(b"\0" * 65538)
            err = await s.recv()
            assert err["code"] == "too_large" and err["fatal"] and await s.recv() == 1009
    go(case)


def test_oversize_text_frame_is_fatal_too_large_1009():
    async def case():
        async with Session() as s:
            await s.hello()
            await s.send_text(" " * 16385 + '{"type":"turn.cancel"}')
            assert (await s.recv())["code"] == "too_large" and await s.recv() == 1009
    go(case)


def test_control_message_flood_is_rate_limited_4429():
    async def case():
        clock = [0.0]
        async with Session(fast_config(clock=lambda: clock[0])) as s:
            await s.hello()
            for _ in range(41):  # burst is 2x20 and the clock is frozen
                await s.send({"type": "turn.cancel"})
            err = await s.recv()
            assert err["code"] == "rate_limited" and err["fatal"] and await s.recv() == 4429
    go(case)


def test_audio_faster_than_the_sustained_rate_is_rate_limited_4429():
    async def case():
        clock = [0.0]
        async with Session(fast_config(clock=lambda: clock[0])) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.recv()
            for _ in range(4):  # bucket holds 2 s = 192000 bytes; the 4th 64000-byte frame overflows it
                await s.send_bytes(b"\0" * 64000)
            msgs = await s.until("error")
            assert msgs[-1]["code"] == "rate_limited" and await s.recv() == 4429
    go(case)


def test_real_time_audio_is_never_rate_limited():
    async def case():
        t = [0.0]
        async with Session(fast_config(clock=lambda: t[0])) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "a1", "input": "audio"})
            await s.recv()
            for _ in range(100):  # 20 ms frames at real time for 2 s
                t[0] += 0.02
                await s.send_bytes(b"\0" * 640)
            await s.send({"type": "turn.end", "turn_id": "a1"})
            msgs = await s.until("reply.done")
            assert not [x for x in msgs if isinstance(x, dict) and x["type"] == "error"]
    go(case)


# --------------------------------------------------------------------------------------------- secrets


def test_no_token_or_hello_payload_reaches_the_logs(caplog):
    caplog.set_level(logging.DEBUG)

    async def case():
        for dev, token in (("web-alice", "mock-alice-token"), ("web-alice", "guess-token-123"), ("zed", "other-secret")):
            async with Session() as s:
                await s.hello(dev, token)
        async with Session() as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            await s.until("reply.done")
    go(case)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("mock-alice-token", "guess-token-123", "other-secret", "mock-kitchen-token", "mock-kid-token"):
        assert secret not in logged
    assert "web-alice" in logged  # the device id is fine to log; the test is meaningful


def test_device_repr_hides_the_token_digest():
    assert "token" not in repr(mock_devices()["web-alice"]).lower()


# ------------------------------------------------------------------------------------- the real-brain hook


class RecordingBrain:
    """A ``Config.brain`` that records what the server hands it, then streams two deltas (or raises, or hangs)."""

    def __init__(self, *, fail: bool = False, hang: bool = False) -> None:
        self.fail, self.hang = fail, hang
        self.calls: list[dict] = []
        self.events: list[str] = []

    async def startup(self) -> None:
        self.events.append("startup")

    async def shutdown(self) -> None:
        self.events.append("shutdown")

    async def on_connect(self, device, conn) -> None:
        self.events.append(f"connect:{device.device_id}")

    def on_disconnect(self, device, conn) -> None:
        self.events.append(f"disconnect:{device.device_id}")

    async def on_turn_done(self, device, conn) -> None:
        self.events.append(f"turn_done:{device.device_id}")

    async def reply(self, *, conn, device, turn_id, text, mode, guest, child):
        self.calls.append({"device": device.device_id, "turn_id": turn_id, "text": text, "mode": mode, "guest": guest,
                           "child": child})
        if self.fail:
            raise RuntimeError("brain exploded")
        yield "one "
        if self.hang:
            await asyncio.sleep(30)
        yield "two"


def _brain_cfg(brain: RecordingBrain):
    return fast_config(brain=brain)


def test_brain_gets_the_effective_guest_child_and_mode_for_each_device_and_hint():
    brain = RecordingBrain()

    async def case():
        for device, hint in (("web-alice", None), ("web-alice", "guest"), ("web-alice", "private"),
                             ("web-kitchen", None), ("web-kid", None)):
            async with Session(_brain_cfg(brain)) as s:
                await s.hello(device)
                await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi",
                              "privacy_hint": hint})
                msgs = await s.until("reply.done")
                assert text_of(msgs) == "one two" and msgs[-1]["reason"] == "complete"
    go(case)
    got = [(c["device"], c["mode"], c["guest"], c["child"]) for c in brain.calls]
    assert got == [
        ("web-alice", "normal", False, False),
        ("web-alice", "normal", True, False),   # a guest hint reaches reply as guest=True
        ("web-alice", "private", False, False),
        ("web-kitchen", "normal", True, False),  # a shared device is a guest with no hint
        ("web-kid", "private", False, True),    # the child device is child and private
    ]


def test_a_spoken_off_the_record_phrase_reaches_the_brain_as_the_mode():
    brain = RecordingBrain()

    async def case():
        async with Session(_brain_cfg(brain)) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "off the record, hi"})
            await s.until("reply.done")
    go(case)
    assert brain.calls[0]["mode"] == "off_the_record"


@pytest.mark.parametrize(("category", "words"), [
    ("auth", "did not accept the key"),
    ("quota", "out of credit or quota"),
    ("region", "not available in this region"),
    ("redirect", "redirected the request"),
    ("network", "cannot be reached"),
    ("unknown", "failed to answer"),
])
def test_an_answer_that_fails_says_what_kind_of_failure_and_never_the_exception_itself(category, words):
    class NoModel(RecordingBrain):
        async def reply(self, **kw):
            e = RuntimeError("http://secret-host.example/v1 said no")
            e.category = category
            raise e
            yield ""

    async def case():
        async with Session(_brain_cfg(NoModel())) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            (said,) = [x["message"] for x in await s.until("reply.done") if isinstance(x, dict) and x["type"] == "error"]
            assert words in said and "secret-host" not in said
    go(case)


def test_a_turn_timeout_does_not_blame_the_chat_model():
    class SlowTurn(RecordingBrain):
        async def reply(self, **kw):
            raise TimeoutError("turn deadline exceeded at secret-host")
            yield ""

    async def case():
        async with Session(_brain_cfg(SlowTurn())) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            (said,) = [x["message"] for x in await s.until("reply.done") if isinstance(x, dict) and x["type"] == "error"]
            assert "the turn took too long" in said
            assert "chat model" not in said and "secret-host" not in said
    go(case)


def test_a_raising_brain_ends_the_turn_with_error_and_still_marks_the_turn_done():
    brain = RecordingBrain(fail=True)

    async def case():
        async with Session(_brain_cfg(brain)) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            msgs = await s.until("reply.done")
            assert msgs[-1] == {"type": "reply.done", "turn_id": "t1", "reason": "error"}
            assert [x["code"] for x in msgs if isinstance(x, dict) and x["type"] == "error"] == ["internal"]
            await s.send({"type": "turn.start", "turn_id": "t2", "input": "text", "text": "again"})
            assert (await s.until("reply.done"))[-1]["reason"] == "error"  # the connection is free for the next turn
    go(case)
    assert brain.events.count("turn_done:web-alice") == 2


def test_cancel_and_disconnect_reach_the_brain():
    brain = RecordingBrain(hang=True)

    async def case():
        async with Session(_brain_cfg(brain)) as s:
            await s.hello()
            await s.send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"})
            await s.until("reply.text")
            await s.send({"type": "turn.cancel", "turn_id": "t1"})
            assert (await s.until("reply.done"))[-1]["reason"] == "cancelled"
            for _ in range(20):
                if "turn_done:web-alice" in brain.events:
                    break
                await asyncio.sleep(0.01)
    go(case)
    assert brain.events == ["connect:web-alice", "turn_done:web-alice", "disconnect:web-alice"]


def test_lifespan_starts_and_stops_the_brain():
    brain = RecordingBrain()

    async def case():
        app = create_app(_brain_cfg(brain))
        to_app: asyncio.Queue = asyncio.Queue()
        out: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(app({"type": "lifespan"}, to_app.get, out.put))
        await to_app.put({"type": "lifespan.startup"})
        assert (await asyncio.wait_for(out.get(), 2))["type"] == "lifespan.startup.complete"
        assert brain.events == ["startup"]
        await to_app.put({"type": "lifespan.shutdown"})
        assert (await asyncio.wait_for(out.get(), 2))["type"] == "lifespan.shutdown.complete"
        await asyncio.wait_for(task, 2)
    go(case)
    assert brain.events == ["startup", "shutdown"]


def test_hello_ok_trims_hints_to_fit_frame_limit():
    from web_client.server import _fit_hello_ok

    limit = int(m.LIMITS["max_text_frame_bytes"])
    names = [f"Person{i:02d}" for i in range(40)]
    terms = [f"HouseholdTerm{i:04d}_" + "a" * 80 for i in range(300)]
    raw_msg = m.HelloOk(
        protocol=1, session="s-1234", mode="normal", guest=False, child=False, user="Alice",
        limits={k: int(m.LIMITS[k]) for k in ("max_text_chars", "max_audio_frame_bytes", "max_turn_audio_s")},
        features=["speaker_attestation", "voice_session", "smoke_check"],
        stt_names=names, stt_terms=terms,
    )
    assert len(m.encode(raw_msg).encode("utf-8")) > limit
    fitted = _fit_hello_ok(raw_msg, limit)
    encoded = m.encode(fitted)
    assert len(encoded.encode("utf-8")) <= limit
    assert fitted.stt_names == names  # names take priority over terms
    assert fitted.stt_terms is not None and len(fitted.stt_terms) < len(terms)
    assert m.parse_server(encoded) == fitted

    # When names alone exceed the frame limit, terms are omitted and names are trimmed to fit.
    huge_names = [f"Name{i:04d}_" + "b" * 100 for i in range(250)]
    names_only = _fit_hello_ok(m.HelloOk(
        protocol=1, session="s-1234", mode="normal", guest=False, child=False,
        stt_names=huge_names, stt_terms=["Term1"],
    ), limit)
    assert len(m.encode(names_only).encode("utf-8")) <= limit
    assert names_only.stt_terms is None
    assert names_only.stt_names is not None and 0 < len(names_only.stt_names) < len(huge_names)

    # Just under the frame limit keeps every hint untouched.
    small = m.HelloOk(
        protocol=1, session="s-1234", mode="normal", guest=False, child=False,
        stt_names=["Alice"], stt_terms=["Pumpernickel"],
    )
    assert _fit_hello_ok(small, len(m.encode(small).encode("utf-8"))) == small
