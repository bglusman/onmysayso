"""End-to-end and unit tests for ``CoreBrain`` and config backend selection."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import json
import logging
import sqlite3
import ssl
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from aiohttp import WSMsgType, web
from core_fixture import (
    GW_DEVICE_ID,
    GW_TOKEN,
    CoreProcess,
    ScriptedTurnChecker,
    StubWSServer,
    free_port,
    utterance_pcm,
    wait_until,
)
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker, TurnCheck, VoiceCore, access_for
from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber
from lkhelpers import ENV

from livekit_agent.brain import ShimBrain
from livekit_agent.config import ConfigError, CoreConfig, parse_config
from onmysayso_client.core_brain import SPOKEN_ERRORS, CoreBrain, _CoreClient, account_tag
from livekit_agent.room_agent import build_core

ALICE = Speaker("@alice:example.org", Tier.ADULT)
BOB = Speaker("@bob:example.org", Tier.ADULT)


def _core_cfg(url: str, **kw: Any) -> CoreConfig:
    defaults: dict[str, Any] = {
        "url": url,
        "device_id": GW_DEVICE_ID,
        "token_env": "CORE_GW_TOKEN",
        "connect_timeout_s": 5.0,
        "turn_timeout_s": 10.0,
        "reidentify_min_score": 0.6,
        "voice_check": "off",
    }
    defaults.update(kw)
    return CoreConfig(**defaults)


def _db_texts(db_path: Path | None) -> list[str]:
    if db_path is None or not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT text FROM events WHERE forgotten_at IS NULL ORDER BY id").fetchall()
    return [str(r[0]) for r in rows]


# ------------------------------------------------------------------ 1. identify -> turn -> office light


async def test_1_identify_turn_toggles_office_light_and_speaks_reply(tmp_path: Path) -> None:
    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    brain = CoreBrain(_core_cfg(core_proc.ws_url), GW_TOKEN, room="living-room")
    t = FakeTransport()
    stt = StubTranscriber("turn on the office light")
    tts = StubSynthesizer()
    vc = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, keep_history=False, guard_s=0)
    try:
        task = asyncio.create_task(vc.run(t))
        t.add_speaker(ALICE)
        t.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: len(tts.said) == 1)
        t.end_speaker(ALICE.identity)
        t.close()
        await task
    finally:
        await brain.close()
        core_proc.stop()

    assert len(core_proc.ha.requests) == 1
    assert core_proc.ha.requests[0]["path"] == "/api/services/light/turn_on"
    assert tts.said and "Done:" in tts.said[0]
    assert "guest mode" not in tts.said[0].lower()
    assert t.played


async def test_1b_wire_sequence_sends_speaker_identify_at_connect() -> None:
    seen: list[dict[str, Any]] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data)
            mtype = data.get("type")
            if mtype == "hello":
                await ws.send_json({
                    "type": "hello.ok",
                    "protocol": 1,
                    "session": "s-1",
                    "mode": "normal",
                    "guest": True,
                    "child": False,
                    "features": ["speaker_attestation"],
                })
            elif mtype == "speaker.identify":
                await ws.send_json({
                    "type": "speaker.state",
                    "account": data["account"],
                    "state": "identified",
                    "reason": "identified",
                })
            elif mtype == "turn.start":
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "Light is on."})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        try:
            access = access_for(Tier.ADULT, None)
            reply = await brain.reply("turn on the office light", [], dataclasses.replace(access, person=ALICE.identity))
            assert reply == "Light is on."
        finally:
            await brain.close()

    assert [m["type"] for m in seen] == ["hello", "speaker.identify", "turn.start"]
    assert seen[0]["client_kind"] == "satellite" and seen[0]["room"] == "!room:example.org"
    assert seen[1] == {
        "type": "speaker.identify",
        "account": "@alice:example.org",
        "method": "account",
    }
    assert seen[2]["speaker"] == {"account": "@alice:example.org"}


async def test_a_turn_of_a_voice_session_goes_only_to_a_core_that_knows_what_it_is() -> None:
    features = ["speaker_attestation"]
    seen: list[dict[str, Any]] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data)
            mtype = data.get("type")
            if mtype == "hello":
                await ws.send_json({
                    "type": "hello.ok",
                    "protocol": 1,
                    "session": "s-1",
                    "mode": "normal",
                    "guest": True,
                    "child": False,
                    "features": list(features),
                })
            elif mtype == "speaker.identify":
                await ws.send_json({
                    "type": "speaker.state",
                    "account": data["account"],
                    "state": "identified",
                    "reason": "identified",
                })
            elif mtype == "turn.start":
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "Light is on."})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        try:
            access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
            assert not brain.knows_voice_sessions
            assert await brain.reply("Hello.", [], access, known_by=KnownBy("voice")) == "Light is on." and not brain.knows_voice_sessions
            assert await brain.reply("Yes.", [], access, known_by=KnownBy("session")) == SPOKEN_ERRORS["core_error"]
            features.append("voice_session")
            await brain._clients[ALICE.identity.lower()].close()
            assert await brain.reply("Yes.", [], access, known_by=KnownBy("session")) == "Light is on." and brain.knows_voice_sessions
        finally:
            await brain.close()
    assert [t["speaker"]["voice"]["how"] for t in seen if t["type"] == "turn.start"] == ["voice", "session"]


@pytest.mark.parametrize(("features", "records_all", "missing"), [
    (["speaker_attestation", "debug_log"], False, True), (["speaker_attestation", "debug_log"], True, False),
    (["speaker_attestation"], False, False)])
async def test_a_device_says_so_when_the_core_debugs_and_it_does_not_save_the_sound(caplog, features, records_all, missing) -> None:
    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": features})
            else:
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified", "reason": "identified"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, records_all=records_all)
        try:
            assert await brain.ensure_connected(ALICE.identity) is None
            assert brain.sound_not_saved is missing
        finally:
            await brain.close()
    assert ("cannot be replayed" in caplog.text) is missing


async def test_a_client_can_connect_before_anyone_speaks_and_is_told_why_it_could_not() -> None:
    seen: list[str] = []
    features, state, reason = ["speaker_attestation"], "identified", "identified"

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data["type"])
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": features})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": state,
                                    "reason": reason})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url, heartbeat_s=20.0), GW_TOKEN)
        try:
            assert await brain.ensure_connected(ALICE.identity) is None
            assert await brain.ensure_connected(ALICE.identity) is None  # still up: nothing is sent again
            assert seen == ["hello", "speaker.identify"]
            state, reason = "unknown", "identify_refused"
            assert await brain.ensure_connected(BOB.identity) == "not_identified"
            features = []
            assert await brain.ensure_connected("@carol:example.org") == "core_old"
        finally:
            await brain.close()
    down = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN)  # the server is gone
    assert await down.ensure_connected(ALICE.identity) == "core_down"
    await down.close()


async def test_game_timeout_uses_existing_gateway_connection_without_text() -> None:
    seen: list[dict[str, Any]] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1",
                                    "mode": "normal", "guest": True, "child": False,
                                    "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"],
                                    "state": "identified", "reason": "identified"})
            elif data["type"] == "turn.start":
                if data["input"] == "game_timeout":
                    await ws.send_json({"type": "reply.text", "turn_id": data["turn_id"],
                                        "seq": 0, "delta": "Fault, hesitation."})
                await ws.send_json({"type": "reply.done", "turn_id": data["turn_id"], "reason": "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        try:
            assert await brain.game_timeout(ALICE.identity) == ""  # no established participant
            access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
            assert await brain.reply("Start game", [], access) == ""
            assert await brain.game_timeout(ALICE.identity) == "Fault, hesitation."
        finally:
            await brain.close()
    starts = [m for m in seen if m["type"] == "turn.start"]
    assert [m["input"] for m in starts] == ["text", "game_timeout"]
    assert "text" not in starts[1]
    assert starts[1]["speaker"] == {"account": ALICE.identity}


# ------------------------------------------------------------------ 2. mixed turn


async def test_2_mixed_turn_keeps_identity_and_stt_gets_filtered_pcm(tmp_path: Path) -> None:
    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    filtered_audio = b"\x00\x20" * 6400  # loud enough to be speech
    checker = ScriptedTurnChecker([
        TurnCheck(score=0.05, mixed=True, pcm=filtered_audio),
        TurnCheck(score=0.05, mixed=True, pcm=filtered_audio),
        TurnCheck(score=0.9, mixed=False, pcm=b"\x00\x21" * 6400),
    ])
    brain = CoreBrain(_core_cfg(core_proc.ws_url), GW_TOKEN, room="kitchen")
    t = FakeTransport()
    stt = StubTranscriber("background chatter", "still mixed", "turn on the office light")
    tts = StubSynthesizer()
    vc = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, turn_checker=checker, keep_history=False, guard_s=0)
    try:
        task = asyncio.create_task(vc.run(t))
        t.add_speaker(ALICE)
        for i in range(1, 4):
            t.feed(ALICE.identity, utterance_pcm())
            await wait_until(lambda n=i: len(tts.said) >= n)
        t.end_speaker(ALICE.identity)
        t.close()
        await task
    finally:
        await brain.close()
        core_proc.stop()

    assert stt.heard[0] == filtered_audio
    assert stt.heard[1] == filtered_audio
    # Two mixed turns with score 0.05 did NOT demote Alice -> third turn toggles the office light.
    assert len(core_proc.ha.requests) == 1
    assert core_proc.ha.requests[0]["path"] == "/api/services/light/turn_on"


# ------------------------------------------------------------------ 3. demotion and voice re-identify


async def test_3_two_bad_scores_demote_no_account_reid_then_voice_reidentifies(tmp_path: Path) -> None:
    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    checker = ScriptedTurnChecker([
        lambda _w, pcm: TurnCheck(score=0.05, mixed=False, pcm=pcm),
        lambda _w, pcm: TurnCheck(score=0.05, mixed=False, pcm=pcm),
        lambda _w, pcm: TurnCheck(score=None, mixed=False, pcm=pcm),   # still demoted: must NOT re-id by account
        lambda _w, pcm: TurnCheck(score=0.85, mixed=False, pcm=pcm),   # >= 0.6 -> re-identifies by voice
    ])
    brain = CoreBrain(_core_cfg(core_proc.ws_url, reidentify_min_score=0.6), GW_TOKEN, room="office")
    t = FakeTransport()
    stt = StubTranscriber("hi", "hello", "turn on the office light", "turn on the office light")
    tts = StubSynthesizer()
    vc = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, turn_checker=checker, keep_history=False, guard_s=0)
    try:
        task = asyncio.create_task(vc.run(t))
        t.add_speaker(ALICE)
        for i in range(1, 4):
            t.feed(ALICE.identity, utterance_pcm())
            await wait_until(lambda n=i: len(tts.said) >= n)
        # Turn 3 ran while demoted: HA must have seen NOTHING.
        assert core_proc.ha.requests == []
        assert "guest mode" in tts.said[2].lower()

        # Turn 4 has score 0.85 >= reidentify_min_score -> voice re-identification succeeds, HA sees light call.
        t.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: len(tts.said) >= 4)
        t.end_speaker(ALICE.identity)
        t.close()
        await task
    finally:
        await brain.close()
        core_proc.stop()

    assert len(core_proc.ha.requests) == 1
    assert core_proc.ha.requests[0]["path"] == "/api/services/light/turn_on"


async def test_3b_demotion_wire_reidentifies_only_by_voice_above_threshold() -> None:
    seen: list[dict[str, Any]] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data)
            mtype = data["type"]
            if mtype == "hello":
                await ws.send_json({
                    "type": "hello.ok", "protocol": 1, "session": "s-1",
                    "mode": "normal", "guest": True, "child": False, "features": ["speaker_attestation"],
                })
            elif mtype == "speaker.identify":
                await ws.send_json({
                    "type": "speaker.state", "account": data["account"], "state": "identified", "reason": "identified",
                })
            elif mtype == "turn.start":
                tid = data["turn_id"]
                if tid == "t-1":
                    await ws.send_json({
                        "type": "speaker.state", "account": "@alice:example.org", "state": "unknown", "reason": "demoted",
                    })
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "ok"})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url, reidentify_min_score=0.6), GW_TOKEN, room="r1")
        acc = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            await brain.reply("one", [], acc, check=TurnCheck(score=0.05, mixed=False, pcm=b""))
            # Demoted now; low score must NOT trigger speaker.identify.
            await brain.reply("two", [], acc, check=TurnCheck(score=0.59, mixed=False, pcm=b""))
            # A mixed recording never reidentifies, even with a high score.
            await brain.reply("mixed", [], acc, check=TurnCheck(score=0.95, mixed=True, pcm=b""))
            # Score >= 0.6 triggers speaker.identify with method="voice" BEFORE turn.start.
            await brain.reply("three", [], acc, check=TurnCheck(score=0.75, mixed=False, pcm=b""))
        finally:
            await brain.close()

    identifies = [m for m in seen if m["type"] == "speaker.identify"]
    assert len(identifies) == 2
    assert identifies[0] == {"type": "speaker.identify", "account": "@alice:example.org", "method": "account"}
    assert identifies[1] == {"type": "speaker.identify", "account": "@alice:example.org", "score": 0.75, "method": "voice"}
    # Confirm the second identify happened immediately before t-4.
    types_and_ids = [(m["type"], m.get("turn_id") or m.get("method")) for m in seen]
    assert types_and_ids == [
        ("hello", None),
        ("speaker.identify", "account"),
        ("turn.start", "t-1"),
        ("turn.start", "t-2"),
        ("turn.start", "t-3"),
        ("speaker.identify", "voice"),
        ("turn.start", "t-4"),
    ]


# ------------------------------------------------------------------ 4. reconnect after kill/restart


async def test_4_reconnect_after_core_kill_and_restart_on_same_port(tmp_path: Path) -> None:
    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    brain = CoreBrain(_core_cfg(core_proc.ws_url, connect_timeout_s=2.0), GW_TOKEN, room="den")
    t = FakeTransport()
    stt = StubTranscriber("turn on the office light", "hello during outage", "turn on the office light")
    tts = StubSynthesizer()
    vc = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, keep_history=False, guard_s=0)
    try:
        task = asyncio.create_task(vc.run(t))
        t.add_speaker(ALICE)
        # Turn 1 works.
        t.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: len(tts.said) >= 1)
        assert len(core_proc.ha.requests) == 1

        # Kill core subprocess; turn 2 during outage speaks core_down.
        core_proc.kill()
        await asyncio.sleep(0.1)
        t.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: len(tts.said) >= 2)
        assert tts.said[1] == SPOKEN_ERRORS["core_down"]

        # Restart core on the SAME port; turn 3 reconnects, re-identifies, and toggles the light.
        core_proc.start()
        t.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: len(tts.said) >= 3)
        assert len(core_proc.ha.requests) == 2

        t.end_speaker(ALICE.identity)
        t.close()
        await task
    finally:
        await brain.close()
        core_proc.stop()


# ------------------------------------------------------------------ 5. core down from the start


async def test_5_core_down_from_start_speaks_core_down_no_exception_no_silence() -> None:
    unused_port = free_port()
    brain = CoreBrain(_core_cfg(f"ws://127.0.0.1:{unused_port}/ws", connect_timeout_s=1.0), GW_TOKEN, room="hall")
    t = FakeTransport()
    stt = StubTranscriber("turn on the office light")
    tts = StubSynthesizer()
    vc = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, keep_history=False, guard_s=0)
    try:
        task = asyncio.create_task(vc.run(t))
        t.add_speaker(ALICE)
        t.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: len(tts.said) >= 1)
        t.end_speaker(ALICE.identity)
        t.close()
        await task
    finally:
        await brain.close()

    assert tts.said == [SPOKEN_ERRORS["core_down"]]
    assert len(t.played) > 0


# ------------------------------------------------------------------ 6. old core (missing features)


@pytest.mark.parametrize("features_field", [None, []])
async def test_6_old_core_without_speaker_attestation_speaks_core_old_logs_error_and_stops(
    caplog: pytest.LogCaptureFixture, features_field: list[str] | None
) -> None:
    received: list[dict[str, Any]] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                received.append(json.loads(msg.data))
                if received[-1]["type"] == "hello":  # each connection: the look at how the device is set, and the turn's
                    payload: dict[str, Any] = {
                        "type": "hello.ok",
                        "protocol": 1,
                        "session": "s-old",
                        "mode": "normal",
                        "guest": True,
                        "child": False,
                    }
                    if features_field is not None:
                        payload["features"] = features_field
                    await ws.send_json(payload)

    caplog.set_level(logging.ERROR, logger="onmysayso_client.core_brain")
    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="kitchen")
        t = FakeTransport()
        tts = StubSynthesizer()
        vc = VoiceCore(transcriber=StubTranscriber("hello"), synthesizer=tts, brain=brain, keep_history=False, guard_s=0)
        try:
            task = asyncio.create_task(vc.run(t))
            t.add_speaker(ALICE)
            t.feed(ALICE.identity, utterance_pcm())
            await wait_until(lambda: len(tts.said) >= 1)
            t.end_speaker(ALICE.identity)
            t.close()
            await task
        finally:
            await brain.close()

    assert tts.said == [SPOKEN_ERRORS["core_old"]]
    assert {m["type"] for m in received} == {"hello"}  # nothing else sent after hello
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(srv.ws_url in msg and "speaker attestation" in msg.lower() for msg in errors)
    assert all(GW_TOKEN not in msg for msg in errors)


# ------------------------------------------------------------------ 7. one connection per (room, account) & hello.room


async def test_7_two_accounts_in_one_room_isolated_and_two_rooms_route_zones_via_hello_room(tmp_path: Path) -> None:
    work_room = "!work-room:example.org"
    home_room = "!home-room:example.org"
    core_proc = CoreProcess(tmp_path, with_zones_room=work_room)
    core_proc.start()

    # Room 1 (home): Alice and Bob share the room; demoting Alice never affects Bob.
    checker_home = ScriptedTurnChecker([
        lambda _w, pcm: TurnCheck(score=0.05, mixed=False, pcm=pcm),  # Alice bad 1
        lambda _w, pcm: TurnCheck(score=0.05, mixed=False, pcm=pcm),  # Alice bad 2 -> demoted
        lambda _w, pcm: TurnCheck(score=None, mixed=False, pcm=pcm),  # Alice turn while demoted -> refused
        lambda _w, pcm: TurnCheck(score=0.9, mixed=False, pcm=pcm),   # Bob turn -> still attested!
    ])
    brain_home = CoreBrain(_core_cfg(core_proc.ws_url), GW_TOKEN, room=home_room)
    t_home = FakeTransport()
    stt_home = StubTranscriber("hi", "hi again", "turn on the office light", "turn on the office light")
    tts_home = StubSynthesizer()
    vc_home = VoiceCore(
        transcriber=stt_home, synthesizer=tts_home, brain=brain_home, turn_checker=checker_home, keep_history=False, guard_s=0
    )

    # Room 2 (work): Alice's turn carries hello.room=work_room -> lands in work.sqlite.
    brain_work = CoreBrain(_core_cfg(core_proc.ws_url), GW_TOKEN, room=work_room)
    t_work = FakeTransport()
    stt_work = StubTranscriber("quarterly roadmap review in work room")
    tts_work = StubSynthesizer()
    checker_work = ScriptedTurnChecker([lambda _w, pcm: TurnCheck(score=0.9, mixed=False, pcm=pcm)])
    vc_work = VoiceCore(transcriber=stt_work, synthesizer=tts_work, brain=brain_work, turn_checker=checker_work,
                        keep_history=False, guard_s=0)

    try:
        task_home = asyncio.create_task(vc_home.run(t_home))
        t_home.add_speaker(ALICE)
        t_home.add_speaker(BOB)

        for i in range(1, 4):
            t_home.feed(ALICE.identity, utterance_pcm())
            await wait_until(lambda n=i: len(tts_home.said) >= n)
        assert core_proc.ha.requests == []  # Alice was demoted, HA saw nothing

        t_home.feed(BOB.identity, utterance_pcm())
        await wait_until(lambda: len(tts_home.said) >= 4)
        assert len(core_proc.ha.requests) == 1  # Bob has his own connection and stayed attested!

        t_home.end_speaker(ALICE.identity)
        t_home.end_speaker(BOB.identity)
        t_home.close()
        await task_home

        task_work = asyncio.create_task(vc_work.run(t_work))
        t_work.add_speaker(ALICE)
        t_work.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: len(tts_work.said) >= 1)
        t_work.end_speaker(ALICE.identity)
        t_work.close()
        await task_work
    finally:
        await brain_home.close()
        await brain_work.close()
        core_proc.stop()

    assert any("quarterly roadmap review in work room" in x for x in _db_texts(core_proc.work_db))
    assert not any("quarterly roadmap review in work room" in x for x in _db_texts(core_proc.home_db))
    # Bob's home-room turn landed in home.sqlite, never in work.sqlite.
    assert any("turn on the office light" in x for x in _db_texts(core_proc.home_db))
    assert not any("turn on the office light" in x for x in _db_texts(core_proc.work_db))


# ------------------------------------------------------------------ 8. backend selection & config validation


def test_8_backend_selection_and_config_validation(raw: dict[str, Any], caplog: pytest.LogCaptureFixture) -> None:
    # Explicit legacy configuration selects ShimBrain and keeps history.
    default_cfg = parse_config(raw, ENV)
    assert default_cfg.brain == "shim" and default_cfg.core is None
    shim_vc = build_core(default_cfg, ENV, room="house")
    assert isinstance(shim_vc._brain, ShimBrain) and shim_vc._keep_history is True

    # brain = "core" with engine = "core" and [core] builds CoreBrain with keep_history=False.
    raw_core = json.loads(json.dumps(raw))
    raw_core["agent"] = {"engine": "core", "brain": "core"}
    raw_core["core"] = {
        "url": "ws://127.0.0.1:8765/ws",
        "device_id": "matrix-gw",
        "token_env": "MY_CORE_TOKEN",
        "voice_labels": {"@Alice:Example.Org": "alice"},
    }
    canary = "CANARY_SECRET_CORE_TOKEN_42"
    cfg_core = parse_config(raw_core, ENV)
    assert cfg_core.brain == "core" and cfg_core.core is not None
    assert cfg_core.core.voice_labels == {"@alice:example.org": "alice"}
    raw_core["agent"] = {}
    default_core = parse_config(raw_core, ENV)
    assert default_core.brain == "core" and default_core.engine == "core"
    raw_core.pop("agent")
    raw_core.pop("llm")
    assert parse_config(raw_core, ENV).brain == "core"
    without_core = {k: v for k, v in raw_core.items() if k != "core"}
    with pytest.raises(ConfigError, match=r"requires the \[core\] section"):
        parse_config(without_core, ENV)
    incompatible = {**raw_core, "agent": {"engine": "session"}}
    with pytest.raises(ConfigError, match="requires .* engine = 'core'"):
        parse_config(incompatible, ENV)
    assert canary not in repr(cfg_core)

    caplog.set_level(logging.DEBUG)
    core_vc = build_core(cfg_core, {**ENV, "MY_CORE_TOKEN": canary}, room="!r:example.org")
    assert isinstance(core_vc._brain, CoreBrain) and core_vc._keep_history is False
    assert core_vc._game_timeout_s == 8
    tuned_vc = build_core(cfg_core, {**ENV, "MY_CORE_TOKEN": canary,
                                     "ONMYSAYSO_QUESTIONS_HESITATION_S": "2.5"}, room="!r:example.org")
    assert tuned_vc._game_timeout_s == 2.5
    for value in ("0", "", "not-a-number", "nan", "inf"):
        with pytest.raises(ConfigError, match="HESITATION_S"):
            build_core(cfg_core, {**ENV, "MY_CORE_TOKEN": canary,
                                  "ONMYSAYSO_QUESTIONS_HESITATION_S": value}, room="!r:example.org")
    assert canary not in repr(core_vc._brain)
    assert canary not in caplog.text

    # Missing token env var fails cleanly at build_core without leaking anything.
    with pytest.raises(ConfigError, match="MY_CORE_TOKEN"):
        build_core(cfg_core, ENV, room="!r:example.org")

    # Window checks require an explicit model and local enrolled profiles.
    raw_win = json.loads(json.dumps(raw_core))
    raw_win["core"]["voice_check"] = "windows"
    with pytest.raises(ConfigError, match="voice_model"):
        parse_config(raw_win, ENV)
    raw_win["core"]["voice_model"] = "campplus"
    raw_win["core"]["voice_profiles"] = "/nonexistent/profiles.npz"
    cfg_win = parse_config(raw_win, ENV)
    with pytest.raises(ConfigError, match="voice checker"):
        build_core(cfg_win, {**ENV, "MY_CORE_TOKEN": canary}, room="!r:example.org")


def test_8_voice_windows_loads_local_profiles(raw: dict[str, Any], tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from onmysayso_voice.speakerid.policy import ProfileStore, Role
    from onmysayso_voice.speakerid.turn_check import WindowTurnChecker
    from onmysayso_voice.speakerid import embedders

    store = ProfileStore()
    store.enroll("alice", Role.ADULT, [np.array([1.0, 0.0])])
    path = tmp_path / "profiles.npz"
    store.save(path)
    monkeypatch.setattr(embedders, "load_embedder", lambda model: lambda samples: np.array([1.0, 0.0]))
    config = json.loads(json.dumps(raw))
    config["agent"] = {"engine": "core", "brain": "core"}
    config["core"] = {"url": "ws://127.0.0.1:8765/ws", "device_id": "matrix-gw", "token_env": "TEST_TOKEN",
                      "voice_check": "windows", "voice_model": "campplus", "voice_profiles": str(path)}
    voice = build_core(parse_config(config, ENV), {**ENV, "TEST_TOKEN": "test-only"})
    assert isinstance(voice._turn_checker, WindowTurnChecker)
    check = asyncio.run(voice._turn_checker.check(ALICE, b"\x00\x20" * 32000))
    assert check is not None and check.score == pytest.approx(1.0)


def test_8a_a_missing_voice_model_of_the_window_check_is_named(raw: dict[str, Any], tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from onmysayso_voice.speakerid.policy import ProfileStore, Role

    store = ProfileStore()
    store.enroll("alice", Role.ADULT, [np.array([1.0, 0.0])])
    store.save(tmp_path / "profiles.npz")
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    config = json.loads(json.dumps(raw))
    config["agent"] = {"engine": "core", "brain": "core"}
    config["core"] = {"url": "ws://127.0.0.1:8765/ws", "device_id": "matrix-gw", "token_env": "TEST_TOKEN",
                      "voice_check": "windows", "voice_model": "campplus", "voice_profiles": str(tmp_path / "profiles.npz")}
    with pytest.raises(ConfigError, match=r"campplus_sv_en_voxceleb_16k\.onnx.*HA_VENDOR_DIR"):
        build_core(parse_config(config, ENV), {**ENV, "TEST_TOKEN": "test-only"})


def test_8aa_a_call_with_people_refuses_to_start_without_the_voice_model(raw: dict[str, Any], tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from onmysayso_voice.speakerid.policy import ProfileStore, Role, VoiceChannel

    store = ProfileStore()
    store.enroll("alice", Role.ADULT, [np.array([1.0, 0.0])], channel=VoiceChannel.CALL)
    store.save(tmp_path / "profiles.npz")
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    config = json.loads(json.dumps(raw))
    config["agent"] = {"engine": "core", "brain": "core"}
    config["core"] = {"url": "ws://127.0.0.1:8765/ws", "device_id": "matrix-gw", "token_env": "TEST_TOKEN"}
    config["people"] = {"profiles": str(tmp_path / "profiles.npz"), "unknown": "call-someone", "accounts": {"alice": "call-alice"}}
    with pytest.raises(ConfigError, match=r"campplus_sv_en_voxceleb_16k\.onnx.*HA_VENDOR_DIR.*call agent does not start"):
        build_core(parse_config(config, ENV), {**ENV, "TEST_TOKEN": "test-only"})


def test_8ab_the_worker_refuses_to_start_without_the_voice_model(raw: dict[str, Any], tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from livekit_agent import __main__ as entry
    from onmysayso_voice.speakerid.policy import ProfileStore, Role, VoiceChannel

    store = ProfileStore()
    store.enroll("alice", Role.ADULT, [np.array([1.0, 0.0])], channel=VoiceChannel.CALL)
    store.save(tmp_path / "profiles.npz")
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path / "moved"))
    monkeypatch.setenv("TEST_TOKEN", "test-only")
    monkeypatch.delenv("ONMYSAYSO_RAW_AUDIO_DIR", raising=False)
    monkeypatch.delenv("ONMYSAYSO_RAW_AUDIO_ACCOUNT", raising=False)
    config = json.loads(json.dumps(raw))
    config["agent"] = {"engine": "core", "brain": "core"}
    config["core"] = {"url": "ws://127.0.0.1:8765/ws", "device_id": "matrix-gw", "token_env": "TEST_TOKEN"}
    config["people"] = {"profiles": str(tmp_path / "profiles.npz"), "unknown": "call-someone", "accounts": {"alice": "call-alice"}}
    started: list[bool] = []
    monkeypatch.setattr(entry, "main_config", lambda: parse_config(config, ENV))
    monkeypatch.setattr(entry, "export_worker_env", lambda _cfg: None)
    monkeypatch.setattr(entry, "expire_at_startup", lambda _d: None)
    monkeypatch.setattr(entry.cli, "run_app", lambda _server: started.append(True))
    with pytest.raises(SystemExit, match=r"campplus_sv_en_voxceleb_16k\.onnx.*call agent does not start"):
        entry.main()
    assert started == []


def test_8b_core_config_rejects_invalid_combinations_urls_and_literal_token(raw: dict[str, Any]) -> None:
    # brain = "core" without [core].
    bad1 = json.loads(json.dumps(raw))
    bad1["agent"] = {"engine": "core", "brain": "core"}
    with pytest.raises(ConfigError, match=r"\[core\]"):
        parse_config(bad1, ENV)

    # brain = "core" with engine = "session".
    bad2 = json.loads(json.dumps(raw))
    bad2["agent"] = {"engine": "session", "brain": "core"}
    bad2["core"] = {"url": "ws://127.0.0.1:8765/ws", "device_id": "gw", "token_env": "TOK"}
    with pytest.raises(ConfigError, match="engine"):
        parse_config(bad2, ENV)

    # In the clear it stays on the house network; encrypted it may go anywhere.
    for bad_url in ("ws://core.example.com/ws", "ws://8.8.8.8:8765/ws", "ws://127.0.0.1:8765/ws?token=leak"):
        bad3 = json.loads(json.dumps(raw))
        bad3["agent"] = {"engine": "core", "brain": "core"}
        bad3["core"] = {"url": bad_url, "device_id": "gw", "token_env": "TOK"}
        with pytest.raises(ConfigError, match=r"\[core\] url"):
            parse_config(bad3, ENV)

    for bad_url in ("ws://user:CANARY_PASSWORD@127.0.0.1/ws", "invalid://user:CANARY_PASSWORD@example.com",
                    "ws://[CANARY_PASSWORD"):
        bad3["core"]["url"] = bad_url
        with pytest.raises(ConfigError) as error:
            parse_config(bad3, ENV)
        assert "CANARY_PASSWORD" not in str(error.value)

    # Literal token in config is refused.
    bad4 = json.loads(json.dumps(raw))
    bad4["agent"] = {"engine": "core", "brain": "core"}
    bad4["core"] = {"url": "ws://127.0.0.1:8765/ws", "device_id": "gw", "token": "secret", "token_env": "TOK"}
    with pytest.raises(ConfigError, match="token"):
        parse_config(bad4, ENV)


# ------------------------------------------------------------------ 9. history ignored & keep_history=False


async def test_9_history_ignored_by_core_brain_and_keep_history_false() -> None:
    seen: list[dict[str, Any]] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data)
            if data["type"] == "hello":
                await ws.send_json({
                    "type": "hello.ok", "protocol": 1, "session": "s-1",
                    "mode": "normal", "guest": True, "child": False, "features": ["speaker_attestation"],
                })
            elif data["type"] == "speaker.identify":
                await ws.send_json({
                    "type": "speaker.state", "account": data["account"], "state": "identified", "reason": "identified",
                })
            elif data["type"] == "turn.start":
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "ok"})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="r1")
        acc = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            await brain.reply(
                "current turn",
                [{"role": "user", "content": "CANARY_HISTORY_NEVER_SENT"}],
                acc,
            )
            # Also drive through VoiceCore with keep_history=False across two turns.
            t = FakeTransport()
            tts = StubSynthesizer()
            vc = VoiceCore(
                transcriber=StubTranscriber("turn one", "turn two"),
                synthesizer=tts,
                brain=brain,
                keep_history=False,
                guard_s=0,
            )
            task = asyncio.create_task(vc.run(t))
            t.add_speaker(ALICE)
            for i in range(1, 3):
                t.feed(ALICE.identity, utterance_pcm())
                await wait_until(lambda n=i: len(tts.said) >= n)
            t.end_speaker(ALICE.identity)
            t.close()
            await task
            assert vc._history == {}
        finally:
            await brain.close()

    assert "CANARY_HISTORY_NEVER_SENT" not in json.dumps(seen)


# ------------------------------------------------------------------ extra: late second_look, errors, timeout, logs


async def test_late_second_look_sends_speaker_check_with_same_turn_id() -> None:
    seen: list[dict[str, Any]] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data)
            if data["type"] == "hello":
                await ws.send_json({
                    "type": "hello.ok", "protocol": 1, "session": "s-1",
                    "mode": "normal", "guest": True, "child": False, "features": ["speaker_attestation"],
                })
            elif data["type"] == "speaker.identify":
                await ws.send_json({
                    "type": "speaker.state", "account": data["account"], "state": "identified", "reason": "identified",
                })
            elif data["type"] == "turn.start":
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "ok"})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})

    async with StubWSServer(handler) as srv:
        checker = ScriptedTurnChecker(
            [lambda _w, pcm: TurnCheck(score=0.9, mixed=False, pcm=pcm)],
            second_looks=[TurnCheck(score=0.05, mixed=False, pcm=b"")],
        )
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="r1")
        t = FakeTransport()
        tts = StubSynthesizer()
        vc = VoiceCore(
            transcriber=StubTranscriber("hello"),
            synthesizer=tts,
            brain=brain,
            turn_checker=checker,
            keep_history=False,
            guard_s=0,
        )
        try:
            task = asyncio.create_task(vc.run(t))
            t.add_speaker(ALICE)
            t.feed(ALICE.identity, utterance_pcm())
            await wait_until(lambda: any(m["type"] == "speaker.check" for m in seen))
            t.end_speaker(ALICE.identity)
            t.close()
            await task
        finally:
            await brain.close()

    turn_start = next(m for m in seen if m["type"] == "turn.start")
    speaker_check = next(m for m in seen if m["type"] == "speaker.check")
    assert speaker_check == {
        "type": "speaker.check",
        "turn_id": turn_start["turn_id"],
        "account": "@alice:example.org",
        "score": 0.05,
        "mixed": False,
    }


async def test_spoken_errors_timeout_cancel_refused_malformed_and_log_privacy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert set(SPOKEN_ERRORS) == {"core_down", "core_error", "core_old", "not_identified"}
    assert all(isinstance(v, str) and v.strip() for v in SPOKEN_ERRORS.values())

    seen: list[dict[str, Any]] = []
    mode = {"case": "timeout"}

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            seen.append(data)
            mtype = data["type"]
            if mtype == "hello":
                await ws.send_json({
                    "type": "hello.ok", "protocol": 1, "session": "s-1",
                    "mode": "normal", "guest": True, "child": False, "features": ["speaker_attestation"],
                })
            elif mtype == "speaker.identify":
                if mode["case"] == "refused":
                    await ws.send_json({
                        "type": "speaker.state", "account": data["account"], "state": "unknown", "reason": "identify_refused",
                    })
                else:
                    await ws.send_json({
                        "type": "speaker.state", "account": data["account"], "state": "identified", "reason": "identified",
                    })
            elif mtype == "turn.start":
                tid = data["turn_id"]
                if mode["case"] == "timeout":
                    continue  # stall until turn.cancel arrives
                if mode["case"] == "error":
                    await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "error"})
                elif mode["case"] == "malformed":
                    await ws.send_str("{not valid json")
                elif mode["case"] == "silent":
                    await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})
                else:
                    await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "CANARY_REPLY_SECRET"})
                    await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})
            elif mtype == "turn.cancel":
                await ws.send_json({"type": "reply.done", "turn_id": data["turn_id"], "reason": "cancelled"})

    caplog.set_level(logging.DEBUG, logger="onmysayso_client.core_brain")
    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url, turn_timeout_s=0.3), GW_TOKEN, room="r1")
        acc = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            # Timeout -> sends turn.cancel and speaks core_error.
            assert await brain.reply("CANARY_UTTERANCE_1", [], acc) == SPOKEN_ERRORS["core_error"]
            assert any(m["type"] == "turn.cancel" for m in seen)

            # reply.done{error} -> speaks core_error.
            mode["case"] = "error"
            assert await brain.reply("CANARY_UTTERANCE_2", [], acc) == SPOKEN_ERRORS["core_error"]

            # Malformed server frame -> closes client (core_down) and reconnects cleanly on next turn.
            mode["case"] = "malformed"
            assert await brain.reply("CANARY_UTTERANCE_3", [], acc) == SPOKEN_ERRORS["core_down"]

            mode["case"] = "ok"
            assert await brain.reply("CANARY_UTTERANCE_4", [], acc) == "CANARY_REPLY_SECRET"

            # A completed, intentionally silent game turn does not speak a core error.
            mode["case"] = "silent"
            assert await brain.reply("CANARY_UTTERANCE_6", [], acc) == ""

            # identify_refused -> speaks not_identified.
            await brain.speaker_left(ALICE.identity)
            mode["case"] = "refused"
            assert await brain.reply("CANARY_UTTERANCE_5", [], acc) == SPOKEN_ERRORS["not_identified"]
        finally:
            await brain.close()

    logged = "\n".join(r.getMessage() for r in caplog.records)
    for forbidden in (GW_TOKEN, "CANARY_UTTERANCE_1", "CANARY_REPLY_SECRET", "@alice:example.org"):
        assert forbidden not in logged
    assert account_tag("@alice:example.org") in logged


# ------------------------------------------------------------------ wake word: the toggle through the real core


SAM = Speaker("@sam:example.org", Tier.RESTRICTED)  # a listed child: the transport ceiling is the lowest tier


async def _listening_call(tmp_path: Path, who: Speaker, *utterances: str, mode: str = "wake_word") -> tuple[VoiceCore, list[str]]:
    from onmysayso_voice.transport import WakeGate

    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    brain = CoreBrain(_core_cfg(core_proc.ws_url), GW_TOKEN, room="!room:example.org")
    t, tts = FakeTransport(), StubSynthesizer()
    vc = VoiceCore(transcriber=StubTranscriber(*utterances), synthesizer=tts, brain=brain, keep_history=False, guard_s=0,
                   wake_gate=WakeGate(mode=mode))
    try:
        task = asyncio.create_task(vc.run(t))
        t.add_speaker(who)
        for n, _ in enumerate(utterances, 1):
            t.feed(who.identity, utterance_pcm())
            await wait_until(lambda n=n: len(tts.said) >= n or vc._gate.counts["ignored"] >= n)
        t.end_speaker(who.identity)
        t.close()
        await task
    finally:
        await brain.close()
        core_proc.stop()
    return vc, tts.said


async def test_wake_word_toggle_by_an_adult_goes_through_core_and_client_in_both_directions(tmp_path: Path) -> None:
    vc, said = await _listening_call(tmp_path, ALICE, "Librarian, switch listening mode to always")
    assert vc.listening_mode == "always" and len(said) == 1  # the reply confirms through the core's own turn

    (tmp_path / "b").mkdir()
    vc, said = await _listening_call(tmp_path / "b", ALICE, "switch listening mode to wake word", mode="always")
    assert vc.listening_mode == "wake_word"
    assert vc._gate.window_open(ALICE.identity)  # the request counts as a wake: no need to say the phrase straight away


async def test_a_listed_child_cannot_toggle_the_mode_through_the_real_core(tmp_path: Path) -> None:
    vc, said = await _listening_call(tmp_path, SAM, "Librarian, switch listening mode to always")
    assert vc.listening_mode == "wake_word" and len(said) == 1  # still answered, but the tool was never offered to a child


async def test_listening_mode_frame_is_applied_only_for_the_completed_turn_it_names() -> None:
    sent: list[str] = []

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified",
                                    "reason": "identified"})
            elif data["type"] == "turn.start":
                tid = data["turn_id"]
                sent.append(tid)
                if len(sent) == 1:
                    await ws.send_json({"type": "listening.mode", "turn_id": "t-99", "mode": "always"})  # not this turn
                    await ws.send_json({"type": "listening.mode", "turn_id": tid, "mode": "always"})
                elif len(sent) == 2:
                    await ws.send_json({"type": "listening.mode", "turn_id": tid, "mode": "wake_word"})
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "Okay."})
                await ws.send_json({"type": "reply.done", "turn_id": tid,
                                    "reason": "error" if len(sent) == 2 else "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        try:
            access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
            await brain.reply("switch", [], access)
            assert brain.take_listening_mode(ALICE.identity) == "always"
            assert brain.take_listening_mode(ALICE.identity) is None  # handed over once
            await brain.reply("again", [], access)  # the core's turn failed: nothing is applied
            assert brain.take_listening_mode(ALICE.identity) is None
            assert brain.take_listening_mode("@nobody:example.org") is None
            # a request nobody collected is cleared by the next turn, even one that never reaches the core
            await brain.reply("switch", [], access)
            client = brain._clients[ALICE.identity]
            client.listening_request = "always"
            client._demoted = True  # identification lost since the core answered
            assert brain.take_listening_mode(ALICE.identity) is None
            client.listening_request, client._demoted = "always", False
            await brain._clients[ALICE.identity].close()
            await brain.reply("again", [], access)
            assert brain.take_listening_mode(ALICE.identity) is None  # reply() cleared the stale request first
        finally:
            await brain.close()


def test_wake_word_config_defaults_overrides_and_validation(raw: dict[str, Any]) -> None:
    base = parse_config(raw, ENV)
    assert (base.wake_word, base.wake_phrases, base.wake_idle_s) == ("required", ("librarian", "hey librarian"), 20.0)
    assert base.wake_mode_for("!any:example.org") == "wake_word"

    on = json.loads(json.dumps(raw))
    on["agent"] = {**raw["agent"], "wake_word": "required", "wake_idle_s": 12, "wake_phrases": ["computer"],
                   "wake_word_rooms": {"!quiet:example.org": "off"}}
    cfg = parse_config(on, ENV)
    assert (cfg.wake_word, cfg.wake_phrases, cfg.wake_idle_s) == ("required", ("computer",), 12.0)
    assert cfg.wake_mode_for("!party:example.org") == "wake_word" and cfg.wake_mode_for("!quiet:example.org") == "always"

    per_room = json.loads(json.dumps(raw))
    per_room["agent"] = {**raw["agent"], "wake_word_rooms": {"!quiet:example.org": "off"}}
    cfg = parse_config(per_room, ENV)
    assert cfg.wake_mode_for("!quiet:example.org") == "always" and cfg.wake_mode_for("!other:example.org") == "wake_word"

    off = json.loads(json.dumps(raw))
    off["agent"] = {**raw["agent"], "wake_word": "off"}
    assert parse_config(off, ENV).wake_mode_for("!any:example.org") == "always"

    for bad in ({"wake_word": "sometimes"}, {"wake_idle_s": 0}, {"wake_phrases": []},
                {"wake_word_rooms": {"!r:example.org": "maybe"}}, {"wake_word_rooms": "!r:example.org"}):
        broken = json.loads(json.dumps(raw))
        broken["agent"] = {**raw["agent"], **bad}
        with pytest.raises(ConfigError, match="wake"):
            parse_config(broken, ENV)

    env_list = parse_config(raw, {**ENV, "LIVEKIT_AGENT_AGENT_WAKE_PHRASES": "computer, hey computer"})
    assert env_list.wake_phrases == ("computer", "hey computer")


def test_stream_first_sentence_is_off_by_default_and_must_be_a_flag(raw: dict[str, Any]) -> None:
    assert parse_config(raw, ENV).stream_first_sentence is False
    on = json.loads(json.dumps(raw))
    on["agent"] = {**raw["agent"], "stream_first_sentence": True}
    assert parse_config(on, ENV).stream_first_sentence is True
    bad = json.loads(json.dumps(raw))
    bad["agent"] = {**raw["agent"], "stream_first_sentence": "yes please"}
    with pytest.raises(ConfigError, match="stream_first_sentence"):
        parse_config(bad, ENV)


def test_build_core_makes_one_gate_per_call_from_the_room_setting(raw: dict[str, Any]) -> None:
    on = json.loads(json.dumps(raw))
    on["agent"] = {**raw["agent"], "wake_word_rooms": {"!open:example.org": "off"}}
    cfg = parse_config(on, ENV)
    opened = build_core(cfg, ENV, room="!open:example.org")
    other = build_core(cfg, ENV, room="!other:example.org")
    assert (opened.listening_mode, other.listening_mode) == ("always", "wake_word")
    other._gate.set_mode("always")  # a voice switch on one call...
    assert build_core(cfg, ENV, room="!other:example.org").listening_mode == "wake_word"  # ...is gone on the next


# ------------------------------------------------------------------ the core announces a due timer into the call


def _announcing_handler(frames: list[dict[str, Any]], sent: list[dict[str, Any]], *, after_turn: bool = True) -> Any:
    """A core that answers one turn ("Okay.") and then pushes ``frames`` outside any turn, like a due timer."""

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified",
                                    "reason": "identified"})
            elif data["type"] == "turn.start":
                sent.append(data)
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "Okay."})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})
                for frame in frames:
                    await ws.send_json(frame)

    return handler


async def test_a_notify_from_the_core_is_spoken_into_the_active_call() -> None:
    sent: list[dict[str, Any]] = []
    timer = {"type": "notify", "kind": "timer", "notify_id": "timer-5", "text": "Your 14 seconds timer is done.",
             "label": "14 seconds", "duration_s": 14}
    async with StubWSServer(_announcing_handler([timer, timer], sent)) as srv:  # a repeated delivery is spoken once
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        t, tts = FakeTransport(), StubSynthesizer()
        vc = VoiceCore(transcriber=StubTranscriber("set a timer"), synthesizer=tts, brain=brain, keep_history=False,
                       guard_s=0, game_timeout_s=0)
        try:
            task = asyncio.create_task(vc.run(t))
            t.add_speaker(ALICE)
            t.feed(ALICE.identity, utterance_pcm())
            await wait_until(lambda: len(tts.said) >= 2)
            await asyncio.sleep(0.2)
            assert tts.said == ["Okay.", "Your 14 seconds timer is done."]
            t.end_speaker(ALICE.identity)
            t.close()
            await task
        finally:
            await brain.close()


async def test_the_voice_call_sends_its_listening_mode_and_word_limit_with_each_turn() -> None:
    from onmysayso_voice.transport import WakeGate

    sent: list[dict[str, Any]] = []
    async with StubWSServer(_announcing_handler([], sent)) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        t, tts = FakeTransport(), StubSynthesizer()
        vc = VoiceCore(transcriber=StubTranscriber("Librarian, what is this", "explain the moon in detail"),
                       synthesizer=tts, brain=brain, keep_history=False, guard_s=0, game_timeout_s=0,
                       wake_gate=WakeGate(mode="wake_word"), reply_target_words=40, reply_detail_words=75)
        try:
            task = asyncio.create_task(vc.run(t))
            t.add_speaker(ALICE)
            for n in (1, 2):
                t.feed(ALICE.identity, utterance_pcm())
                await wait_until(lambda n=n: len(sent) >= n)
            t.end_speaker(ALICE.identity)
            t.close()
            await task
        finally:
            await brain.close()
    assert [(s["listening_mode"], s["reply_max_words"]) for s in sent] == [("wake_word", 40), ("wake_word", 75)]
    assert all(m.parse_client(json.dumps(s)) for s in sent)


def _streaming_handler(deltas: list[str], sent: list[dict[str, Any]]) -> Any:
    """A core that streams one reply as several reply.text frames, like the model's tokens."""

    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified",
                                    "reason": "identified"})
            elif data["type"] == "turn.start":
                sent.append(data)
                for seq, delta in enumerate(deltas):
                    await ws.send_json({"type": "reply.text", "turn_id": data["turn_id"], "seq": seq, "delta": delta})
                await ws.send_json({"type": "reply.done", "turn_id": data["turn_id"], "reason": "complete"})

    return handler


async def test_the_core_brain_hands_each_streamed_piece_to_the_voice_call_as_it_arrives() -> None:
    pieces = ["It is cloudy ", "today. Take a ", "coat with you."]
    async with StubWSServer(_streaming_handler(pieces, [])) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        seen: list[str] = []
        try:
            out = await brain.reply("weather", [], dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity), on_delta=seen.append)
        finally:
            await brain.close()
    assert brain.accepts_stream and seen == pieces and out == "".join(pieces)


@pytest.mark.parametrize("hook", ["taken", "failing", "none"])
async def test_an_interim_line_goes_to_its_own_hook_and_is_no_part_of_the_reply(hook: str) -> None:
    async def handler(ws: web.WebSocketResponse) -> None:
        inner = _streaming_handler(["They are ", "off again."], [])

        class Marked:
            def __aiter__(self) -> Any:
                return ws.__aiter__()

            async def send_json(self, data: dict[str, Any]) -> None:
                if data["type"] == "reply.text":
                    if data["seq"] == 0:
                        await ws.send_json({**data, "delta": "Just a moment. ", "interim": True})
                    data = {**data, "seq": data["seq"] + 1}
                await ws.send_json(data)

        await inner(Marked())  # type: ignore[arg-type]

    lines: list[str] = []
    seen: list[str] = []

    def failing(_: str) -> None:
        raise RuntimeError("hook")

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        try:
            out = await brain.reply("x", [], dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity), on_delta=seen.append,
                                    on_interim={"taken": lines.append, "failing": failing, "none": None}[hook])
        finally:
            await brain.close()
    assert brain.accepts_interim and out == "They are off again." == "".join(seen)
    assert lines == (["Just a moment. "] if hook == "taken" else [])


async def test_a_failing_early_speech_hook_does_not_end_the_turn() -> None:
    def boom(_: str) -> None:
        raise RuntimeError("hook")

    async with StubWSServer(_streaming_handler(["One ", "two three."], [])) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        try:
            out = await brain.reply("x", [], dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity), on_delta=boom)
        finally:
            await brain.close()
    assert out == "One two three."


async def test_a_malformed_or_unrouted_notify_is_refused_or_dropped_without_a_crash() -> None:
    sent: list[dict[str, Any]] = []
    bad = {"type": "notify", "kind": "weather", "notify_id": "n-1", "text": "x"}  # not a kind the protocol knows
    async with StubWSServer(_announcing_handler([bad], sent)) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            assert await brain.reply("hi", [], access) == "Okay."
            await asyncio.sleep(0.2)
            client = brain._clients[ALICE.identity]
            assert client._ws is None or client._ws.closed  # the malformed frame closed the connection like any other
        finally:
            await brain.close()

    unrouted = {"type": "notify", "kind": "timer", "notify_id": "n-2", "text": "Your timer is done."}
    async with StubWSServer(_announcing_handler([unrouted], sent)) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        try:
            assert await brain.reply("hi", [], access) == "Okay."  # no voice call listens: dropped, not spoken
            await asyncio.sleep(0.2)
            assert not brain._clients[ALICE.identity]._ws.closed
        finally:
            await brain.close()


async def test_a_reply_done_marked_verbatim_is_handed_over_once() -> None:
    async def handler(ws: web.WebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified",
                                    "reason": "identified"})
            elif data["type"] == "turn.start":
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "Fault, a statement."})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete",
                                    "verbatim": data["turn_id"] == "t-1"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            await brain.reply("a statement", [], access)
            assert brain.take_verbatim(ALICE.identity) is True
            assert brain.take_verbatim(ALICE.identity) is False  # once
            await brain.reply("a question", [], access)
            assert brain.take_verbatim(ALICE.identity) is False
        finally:
            await brain.close()


async def test_core_brain_reads_and_resets_turn_flags():
    from aiohttp import WSMsgType

    async def handler(ws) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified",
                                    "reason": "identified"})
            elif data["type"] == "turn.start":
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "ok"})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete",
                                    "game_active": tid == "t-1", "program_running": tid == "t-1"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            await brain.reply("start", [], access)
            assert brain.turn_flags(ALICE.identity) == (True, True)
            await brain.reply("after", [], access)
            assert brain.turn_flags(ALICE.identity) == (False, False)
        finally:
            await brain.close()



async def test_an_older_core_that_says_nothing_about_games_is_treated_as_before():
    from aiohttp import WSMsgType

    async def handler(ws) -> None:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal", "guest": True,
                                    "child": False, "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"], "state": "identified",
                                    "reason": "identified"})
            elif data["type"] == "turn.start":
                tid = data["turn_id"]
                await ws.send_json({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "ok"})
                await ws.send_json({"type": "reply.done", "turn_id": tid, "reason": "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            await brain.reply("start", [], access)
            assert brain.turn_flags(ALICE.identity) is None  # arm the countdown, do not forward "stop" after it
        finally:
            await brain.close()


async def test_older_core_through_voice_core_closes_stop_after_countdown():
    """No loopback socket: feed reply.done without flags directly through CoreBrain + VoiceCore."""
    from onmysayso_voice.transport import VoiceCore, WakeGate
    from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer, StubTranscriber

    brain = CoreBrain(_core_cfg("ws://127.0.0.1:9/ws"), GW_TOKEN, room="!room:example.org")
    client = brain._client_for(ALICE.identity.lower())
    sent: list[dict] = []

    class FakeWS:
        closed = False

        async def close(self) -> None:
            self.closed = True

        async def send_str(self, raw: str) -> None:
            data = json.loads(raw)
            sent.append(data)
            tid = data["turn_id"]
            if data["input"] == "text":
                client._dispatch_server_msg({"type": "reply.text", "turn_id": tid, "seq": 0, "delta": "hi back"})
            client._dispatch_server_msg({"type": "reply.done", "turn_id": tid, "reason": "complete"})

    client._ws = FakeWS()
    client._identified = True
    client._demoted = False
    t, tts = FakeTransport(), StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("Librarian, hi", "stop"), synthesizer=tts, brain=brain,
                     guard_s=0, game_timeout_s=0.12, wake_gate=gate)

    task = asyncio.create_task(core.run(t))
    try:
        t.add_speaker(ALICE)
        t.feed(ALICE.identity, b"\x00\x00" * 4800 + (b"\x40\x1f" * 9600) + b"\x00\x00" * 14400)
        await asyncio.sleep(0.05)
        assert brain.turn_flags(ALICE.identity) is None
        assert core._game_timer_identity == ALICE.identity
        await asyncio.sleep(0.2)  # countdown expires with empty timeout; window still open
        assert core._game_timer_identity is None and gate.window_open(ALICE.identity)
        t.feed(ALICE.identity, b"\x00\x00" * 4800 + (b"\x40\x1f" * 9600) + b"\x00\x00" * 14400)
        await asyncio.sleep(0.15)
        assert [m["text"] for m in sent if m["input"] == "text"] == ["hi"]
        assert tts.said[-1] == "Okay."
        assert not gate.window_open(ALICE.identity)
    finally:
        t.close()
        await task
        await brain.close()


async def test_program_state_updates_cached_flag_so_kid_stop_says_okay():
    from onmysayso_voice.transport.wake_gate import WakeGate

    brain = CoreBrain(_core_cfg("ws://127.0.0.1:9/ws"), GW_TOKEN, room="!room:example.org")
    kid_id = "@kid:example.org"
    kid = Speaker(identity=kid_id, ceiling=Tier.RESTRICTED)
    alice_client = brain._client_for(ALICE.identity)
    kid_client = brain._client_for(kid_id)
    # Program started on ALICE's connection, then ended in silence.
    alice_client.last_flags = (False, True)
    kid_client.last_flags = (False, False)
    assert alice_client._dispatch_server_msg({"type": "program.state", "running": "yes"}) is False
    assert alice_client._dispatch_server_msg({"type": "program.state", "running": 1}) is False
    assert alice_client._dispatch_server_msg({"type": "program.state", "running": False}) is True
    assert brain.turn_flags(ALICE.identity) == (False, False)
    t, tts = FakeTransport(), StubSynthesizer()
    gate = WakeGate(mode="wake_word", idle_s=30.0)
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=tts, brain=brain, guard_s=0, wake_gate=gate)
    task = asyncio.create_task(core.run(t))
    try:
        t.add_speaker(ALICE)
        t.add_speaker(kid)
        await asyncio.sleep(0.05)
        gate.open_window(kid_id, 30.0)
        t.feed(kid_id, b"\x00\x00" * 4800 + (b"\x40\x1f" * 9600) + b"\x00\x00" * 14400)
        await asyncio.sleep(0.15)
        assert tts.said == ["Okay."]
        assert not gate.window_open(kid_id)
        # program.state(running=True) updates the flag; older core (None) stays None.
        assert alice_client._dispatch_server_msg({"type": "program.state", "running": True}) is True
        assert brain.turn_flags(ALICE.identity) == (False, True)
        alice_client.last_flags = None
        assert alice_client._dispatch_server_msg({"type": "program.state", "running": False}) is True
        assert brain.turn_flags(ALICE.identity) is None
    finally:
        t.close()
        await task
        await brain.close()


@pytest.mark.parametrize("external_session", [False, True])
async def test_gateway_redirect_never_sends_credentials(external_session):
    import aiohttp

    visited = []
    received = []

    async def target(request):
        visited.append(True)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for message in ws:
            received.append(message)
        return ws

    target_app = web.Application()
    target_app.router.add_get("/ws", target)
    target_runner = web.AppRunner(target_app)
    await target_runner.setup()
    target_site = web.TCPSite(target_runner, "127.0.0.1", 0)
    await target_site.start()
    target_port = target_site._server.sockets[0].getsockname()[1]

    async def redirect(_request):
        raise web.HTTPFound(f"http://127.0.0.1:{target_port}/ws")

    source_app = web.Application()
    source_app.router.add_get("/ws", redirect)
    source_runner = web.AppRunner(source_app)
    await source_runner.setup()
    source_site = web.TCPSite(source_runner, "127.0.0.1", 0)
    await source_site.start()
    source_port = source_site._server.sockets[0].getsockname()[1]
    session = aiohttp.ClientSession() if external_session else None
    brain = CoreBrain(_core_cfg(f"ws://127.0.0.1:{source_port}/ws"), GW_TOKEN, session=session)
    try:
        access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        assert await brain.reply("hello", [], access) == SPOKEN_ERRORS["core_down"]
        assert visited == ([True] if external_session else [])
        assert received == []
    finally:
        await brain.close()
        if session is not None:
            await session.close()
        await source_runner.cleanup()
        await target_runner.cleanup()


def test_gateway_peer_address_is_checked_before_authentication():
    from types import SimpleNamespace
    from onmysayso_client.core_brain import _CoreConnectionError, _require_local_peer

    def response(peer):
        transport = SimpleNamespace(get_extra_info=lambda _key: peer)
        return SimpleNamespace(connection=SimpleNamespace(transport=transport))

    for peer in (("127.0.0.1", 123), (".".join(map(str, (192, 168, 1, 2))), 123), ("::1", 123, 0, 0)):
        _require_local_peer(response(peer))
    for peer in (None, (), ("8.8.8.8", 123), ("not-an-ip", 123)):
        with pytest.raises(_CoreConnectionError):
            _require_local_peer(response(peer))


@pytest.mark.parametrize("session_options", [
    {"trust_env": True},
    {"proxy": "http://127.0.0.1:1234"},
])
async def test_gateway_rejects_proxy_session(session_options):
    import aiohttp

    async with aiohttp.ClientSession(**session_options) as session:
        brain = CoreBrain(_core_cfg("ws://127.0.0.1:1234/ws"), GW_TOKEN, session=session)
        try:
            access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
            assert await brain.reply("hello", [], access) == SPOKEN_ERRORS["core_down"]
        finally:
            await brain.close()


@pytest.mark.parametrize("tier,hint", [(Tier.ADULT, None), (Tier.TEEN, "teen"), (Tier.RESTRICTED, "restricted")])
async def test_what_the_participants_list_withholds_travels_with_the_turn(tier, hint):
    hints = []

    async def handler(ws):
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if data["type"] == "hello":
                await ws.send_json({"type": "hello.ok", "protocol": 1, "session": "s-1", "mode": "normal",
                                    "guest": True, "child": False, "features": ["speaker_attestation"]})
            elif data["type"] == "speaker.identify":
                await ws.send_json({"type": "speaker.state", "account": data["account"],
                                    "state": "identified", "reason": "identified"})
            elif data["type"] == "turn.start":
                hints.append(data.get("privacy_hint"))
                await ws.send_json({"type": "reply.done", "turn_id": data["turn_id"], "reason": "complete"})

    async with StubWSServer(handler) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="den")
        try:
            access = dataclasses.replace(access_for(tier, None), person=ALICE.identity)
            await brain.reply("hello", [], access)
            assert hints == [hint]
        finally:
            await brain.close()


def _own_certificate(folder: Path) -> Path:
    """A certificate for this machine that nobody vouches for, and its key, in one file."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(1)
            .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False).sign(key, hashes.SHA256()))
    path = folder / "own.pem"
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return path


@pytest.mark.parametrize("trusted, name", [(False, "localhost"), (True, "localhost"), (True, "127.0.0.1")])  # the last is not in the certificate
async def test_the_token_goes_only_to_a_core_whose_certificate_is_trusted_and_has_its_name(tmp_path, monkeypatch, trusted, name):
    ours = trusted and name == "localhost"
    pem, heard = _own_certificate(tmp_path), []

    async def core(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        heard.append(await ws.receive_json())
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/ws", core)
    runner = web.AppRunner(app)
    await runner.setup()
    serving = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    serving.load_cert_chain(pem)
    site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=serving)
    await site.start()
    if trusted:
        monkeypatch.setenv("SSL_CERT_FILE", str(pem))
    url = f"wss://{name}:{runner.addresses[0][1]}/ws"
    try:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=False)) as careless:  # its checks are off: ours are not
            client = _CoreClient(_core_cfg(url), GW_TOKEN, "", "@a:example.org", lambda: careless)
            with pytest.raises(Exception, match="expected text" if ours else "certificate"):
                await client._connect_and_identify()
    finally:
        await runner.cleanup()
    assert [h["token"] for h in heard] == ([GW_TOKEN] if ours else [])


@pytest.mark.parametrize("url, sent", [("wss://core.example.org/ws", True), ("ws://core.local/ws", False)])
async def test_a_core_outside_the_house_gets_the_token_over_tls_only(url, sent):
    """``core.local`` is a name of the house network that here answers from a public address."""
    ws = AsyncMock(closed=True)
    ws._response = MagicMock(history=())
    ws._response.connection.transport.get_extra_info.return_value = ("8.8.8.8", 443)
    ws.receive.return_value = MagicMock(type=aiohttp.WSMsgType.CLOSED)
    client = _CoreClient(_core_cfg(url), GW_TOKEN, "", "@a:example.org", lambda: MagicMock(ws_connect=AsyncMock(return_value=ws)))
    with pytest.raises(Exception, match="expected text" if sent else "outside the house network"):
        await client._connect_and_identify()
    assert ws.send_str.called == sent


async def test_how_a_shared_microphone_knows_the_speaker_goes_to_the_core() -> None:
    from onmysayso_voice.speakerid.picker import KnownBy

    sent: list[dict[str, Any]] = []
    async with StubWSServer(_announcing_handler([], sent)) as srv:
        brain = CoreBrain(_core_cfg(srv.ws_url), GW_TOKEN, room="!room:example.org")
        access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
        try:
            await brain.reply("hi", [], access, known_by=KnownBy("none", "not_alike", "alex", ("alex", "sam")))
            await brain.reply("hi", [], access)
        finally:
            await brain.close()
    assert sent[0]["speaker"]["voice"] == {"how": "none", "why": "not_alike", "nearest": "alex", "saved": ["alex", "sam"]}
    assert "voice" not in sent[1]["speaker"]
    assert all(m.parse_client(json.dumps(s)) for s in sent)


# ------------------------------------------------------------------ household announcements


async def test_an_announcement_goes_to_satellites_only_and_comes_back_as_told_when_it_plays(tmp_path: Path) -> None:
    """The real endpoint: two satellites and an open Matrix chat. The chat is no room of the house, and one satellite never plays it."""
    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    cfg = _core_cfg(core_proc.ws_url)
    kitchen, office = (CoreBrain(cfg, GW_TOKEN, room=room, in_house=True) for room in ("kitchen", "office"))
    chat = CoreBrain(cfg, GW_TOKEN, room="!room:example.org")
    heard: list[tuple[str, str, int | None]] = []
    plays, alice = True, dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)

    def office_hears(account: str, notify_id: str, text: str, keep_s: int | None) -> None:
        heard.append(("office", text, keep_s))
        if plays:
            office.notify_state(account, notify_id, "playing")

    office.set_household_notify_sink(office_hears)
    chat.set_notify_sink(lambda *a: heard.append(("chat", a[2], None)))
    try:
        for brain, who in ((kitchen, ALICE), (office, BOB), (chat, BOB)):
            assert await brain.ensure_connected(who.identity) is None
        said = await kitchen.reply("tell everybody dinner is ready", [], alice)
        assert said == "Told the office."
        assert [(room, text) for room, text, _ in heard] == [("office", "From the kitchen: dinner is ready.")]
        assert heard[0][2] is not None and 110 <= heard[0][2] <= 120
        plays = False
        assert await kitchen.reply("tell the office lunch is ready", [], alice) == "I'll tell the office as soon as it's free."
    finally:
        for brain in (kitchen, office, chat):
            await brain.close()
        core_proc.stop()


async def test_a_client_that_cannot_speak_an_announcement_says_so_and_shows_it_to_nobody() -> None:
    sent: list[dict[str, Any]] = []

    class FakeWs:
        closed = False

        async def send_str(self, data: str) -> None:
            sent.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

    client = _CoreClient(_core_cfg("ws://127.0.0.1:9/ws"), "tok", "!room:example.org", ALICE.identity, lambda: None)
    client._ws = FakeWs()  # type: ignore[assignment]
    told: list[Any] = []
    client.notify_sink = lambda *a: told.append(a)
    frame = {"type": "notify", "kind": "announcement", "notify_id": "ann-1", "text": "Alice says: hi.", "household": True}
    assert client._dispatch_notify(frame) is True
    assert client._dispatch_notify({**frame, "notify_id": "ann-2", "expires_in_s": "soon"}) is False
    await asyncio.sleep(0.02)
    assert told == [] and sent == [{"type": "notify.state", "notify_id": "ann-1", "state": "dropped"}]


# ------------------------------------------------------------------ the person goes on speaking (the queue of a call)


async def test_going_on_speaking_gives_the_turn_up_in_the_core_too_and_what_was_asked_is_remembered(tmp_path: Path) -> None:
    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    brain = CoreBrain(_core_cfg(core_proc.ws_url), GW_TOKEN, room="living-room")
    access = dataclasses.replace(access_for(Tier.ADULT, None), person=ALICE.identity)
    try:
        slow = asyncio.create_task(brain.reply("tell me slowly which mountain is the highest", [], access, reply_max_words=40))
        assert await asyncio.to_thread(core_proc.llm.asked.wait, 10)
        assert not brain.action_in_progress(ALICE.identity)  # a question may be cut
        slow.cancel()
        with pytest.raises(asyncio.CancelledError):
            await slow
        core_proc.llm.clear()
        assert await brain.reply("in Europe, I mean", [], access) == "Heard: in Europe, I mean"  # not "busy"
        sent = [str(msg.get("content")) for msg in core_proc.llm.requests[-1]["messages"]]
        assert any("which mountain is the highest" in c for c in sent) and any("went on speaking" in c for c in sent)
        # Not what may never have been meant for the assistant.
        core_proc.llm.asked.clear()
        aside = asyncio.create_task(brain.reply("she slowly walked to the bus", [], access, reply_max_words=40, turn_source="followup"))
        assert await asyncio.to_thread(core_proc.llm.asked.wait, 10)
        aside.cancel()
        await asyncio.gather(aside, return_exceptions=True)
        await brain.reply("what day is it", [], access)
        assert not any("walked to the bus" in str(msg.get("content")) for msg in core_proc.llm.requests[-1]["messages"])
    finally:
        await brain.close()
        core_proc.stop()


async def test_a_light_that_is_being_switched_is_not_cut_and_told_with_the_next_answer(tmp_path: Path) -> None:
    core_proc = CoreProcess(tmp_path)
    core_proc.start()
    core_proc.ha.answers.clear()
    brain = CoreBrain(_core_cfg(core_proc.ws_url), GW_TOKEN, room="living-room")
    t, tts = FakeTransport(), StubSynthesizer()
    vc = VoiceCore(transcriber=StubTranscriber("turn on the office light", "what is a heat pump"), synthesizer=tts, brain=brain,
                   keep_history=False, guard_s=0, wait_sign_s=0)
    try:
        task = asyncio.create_task(vc.run(t))
        t.add_speaker(ALICE)
        t.feed(ALICE.identity, utterance_pcm())
        await wait_until(lambda: brain.action_in_progress(ALICE.identity))
        t.feed(ALICE.identity, utterance_pcm())
        await asyncio.sleep(0.3)
        assert tts.said == []
        core_proc.ha.answers.set()
        await wait_until(lambda: len(tts.said) == 1)
        assert not brain.action_in_progress(ALICE.identity)
        t.end_speaker(ALICE.identity)
        t.close()
        await task
    finally:
        await brain.close()
        core_proc.stop()
    assert [r["path"] for r in core_proc.ha.requests] == ["/api/services/light/turn_on"]  # once
    assert "Done:" in tts.said[0] and tts.said[0].endswith("Heard: what is a heat pump")
