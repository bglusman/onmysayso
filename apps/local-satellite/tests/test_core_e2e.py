"""The satellite against the REAL core (``core-py/endpoint.py`` in a subprocess) with a fake model and a fake Home Assistant."""

import asyncio
import json
from pathlib import Path

import pytest
from core_fixture import CoreProcess, free_port, sha256_hex
from satfakes import ACCOUNT, FakeRoom, Stt, Tts, config, parts, until, wake_and

from local_satellite.session import Session

TOKEN = "CANARY_SATELLITE_TOKEN_1234"


def start_core(tmp_path: Path, ceiling: str = "adult") -> CoreProcess:
    core = CoreProcess(tmp_path)
    raw = json.loads(core.cfg_path.read_text())
    raw["devices"].append({
        "device_id": "office-satellite", "token_sha256": sha256_hex(TOKEN), "user": None, "ceiling": "unknown", "gateway": True,
        "attested_accounts": {ACCOUNT: {"person": "Alice", "ceiling": ceiling}},
    })
    core.cfg_path.write_text(json.dumps(raw))
    core.start()
    return core


def session(core: CoreProcess, fake_room: FakeRoom, stt: Stt, tts: Tts, token: str = TOKEN, **sections) -> Session:
    cfg = config(core={"url": core.ws_url}, **sections)
    return Session(cfg, fake_room, stt=stt, tts=tts, **parts(environ={"SAT_TOKEN": token}))


async def test_a_spoken_request_reaches_the_core_as_this_devices_own_account_and_the_answer_is_played(tmp_path):
    core, room, tts = start_core(tmp_path), FakeRoom(), Tts()
    s = session(core, room, Stt("Librarian, turn on the office light"), tts)
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s._core_problem is None)  # connected and identified before anyone has spoken
        room.speak(wake_and())
        await until(lambda: tts.said and not s._playing, 15)
        assert [r["path"] for r in core.ha.requests] == ["/api/services/light/turn_on"]
        assert "Done" in tts.said[0] and "guest" not in tts.said[0].lower()
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
        core.stop()


@pytest.mark.parametrize("said", ["disable the wake word", "the listening mode: always"])  # known to the core; left to the model
async def test_asking_it_to_listen_all_the_time_changes_nothing(tmp_path, said):
    core, room, tts = start_core(tmp_path), FakeRoom(), Tts()
    s = session(core, room, Stt(f"Librarian, {said}"), tts)
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s._core_problem is None)
        room.speak(wake_and())
        await until(lambda: tts.said and not s._playing, 15)
        assert s.wake_gate.mode == "wake_word" and "always" not in tts.said[0].lower().replace(said, "")
        assert ("can't change that by voice" in tts.said[0]) == said.startswith("disable")
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
        core.stop()


async def test_a_timer_rings_on_a_satellite_that_has_been_quiet_since(tmp_path):
    core, room, tts = start_core(tmp_path), FakeRoom(), Tts()
    core.kill()
    raw = json.loads(core.cfg_path.read_text())
    raw["time_scale"] = 0.05  # a minute is three seconds
    core.cfg_path.write_text(json.dumps(raw))
    core.start()
    s = session(core, room, Stt("Librarian, set a 60 second timer"), tts)
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s._core_problem is None)
        room.speak(wake_and())
        await until(lambda: any("timer" in t.lower() and "done" in t.lower() for t in tts.said[1:]), 15)
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
        core.stop()


async def test_a_shared_room_cannot_switch_a_light_even_when_the_core_entry_says_adult(tmp_path):
    core, room, tts = start_core(tmp_path), FakeRoom(), Tts()
    s = session(core, room, Stt("Librarian, turn on the office light"), tts, room={"kind": "shared"})
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s._core_problem is None)
        room.speak(wake_and())
        await until(lambda: tts.said, 15)
        assert core.ha.requests == [] and "Heard" in tts.said[0]  # the model answered, and was not even offered the light
        assert "office_light" not in core.llm.requests[-1]["tools"]
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
        core.stop()


@pytest.mark.parametrize("problem", ["wrong token", "no core"])
async def test_a_core_that_refuses_or_is_away_is_shown_and_never_fatal(tmp_path, problem):
    core, room, tts = start_core(tmp_path), FakeRoom(), Tts()
    if problem == "no core":
        s = Session(config(core={"url": f"ws://127.0.0.1:{free_port()}/ws"}), room, stt=Stt("Librarian, hi"), tts=tts,
                    **parts(environ={"SAT_TOKEN": TOKEN}))
    else:
        s = session(core, room, Stt("Librarian, hi"), tts, token="CANARY_WRONG_TOKEN")
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s._core_problem == "core unreachable")
        room.speak(wake_and())
        await until(lambda: tts.said, 15)
        assert "can't reach" in tts.said[0]
        assert "CANARY" not in s.state_line()
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
        core.stop()
