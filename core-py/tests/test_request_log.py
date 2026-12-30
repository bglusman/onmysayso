"""The debug log of exact model requests: what it saves, what it must not, and when it deletes."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import call_rig as rig
from household.authority import Cap
from household.config import _parse_debug, parse_config
from household.llm import AbortableOpenAIToolChat, BrainError, CancelHandle
from household.memory_view import MAX_HISTORY_TURNS
from household.request_log import Expiry, RequestLog, TurnTrace, prune

ON = {"save_requests": True}


def saved(tmp_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for f in sorted((tmp_path / "state" / "request-log").glob("*.jsonl")) for line in f.read_text().splitlines()]


def talk(tmp_path: Path, *turns: tuple[str, str | None], **extra: Any) -> list[dict[str, Any]]:
    """Say each (text, privacy hint) to the real core. Returns the request bodies that the model server received."""
    received: list[dict[str, Any]] = []

    def model(body: Any) -> rig.Step:
        received.append(body)
        if body["messages"][-1]["role"] == "tool":
            return [("text", "It is on.")]
        return [("call", "home_assistant", {"request": "is the lamp on"})]

    async def go() -> None:
        async with rig.voice_call(tmp_path, model, **extra) as (call, _, _):
            for text, hint in turns:
                await call.say(text, hint, voice=True)

    asyncio.run(go())
    return received


def test_a_turn_is_saved_exactly_as_the_model_got_it(tmp_path: Path) -> None:
    received = talk(tmp_path, ("Is the lamp glowing?", None), debug=ON)
    [turn] = saved(tmp_path)
    assert [c["body"] for c in turn["calls"]] == received and len(received) == 2
    assert turn["heard"] == "Is the lamp glowing?" and "It is on." in turn["reply"] and turn["outcome"] == "complete"
    assert turn["calls"][0]["tool_calls"][0]["function"]["name"] == "home_assistant"
    assert turn["calls"][1]["text"] == "It is on." and turn["calls"][1]["total_ms"] is not None


@pytest.mark.parametrize("debug", [ON, None])
def test_a_voice_device_is_told_whether_requests_are_saved(tmp_path: Path, debug: dict[str, Any] | None) -> None:
    told: list[Any] = []

    async def go() -> None:
        async with rig.voice_call(tmp_path, lambda body: [("text", "Hi.")], **({"debug": debug} if debug else {})) as (call, _, _):
            told.append("debug_log" in call.features)

    asyncio.run(go())
    assert told == [bool(debug)]


def test_a_private_turn_is_marked_so_that_a_viewer_can_leave_it_out(tmp_path: Path) -> None:
    talk(tmp_path, ("Is the lamp glowing?", None), ("Is the secret lamp glowing?", "private"), debug=ON)
    assert [(t["mode"], t["private"]) for t in saved(tmp_path)] == [("normal", False), ("private", True)]


@pytest.mark.parametrize(("ceiling", "own", "private"), [("teen", False, True), ("child", True, True), ("adult", False, False)])
def test_what_memory_keeps_for_one_person_alone_is_private_in_the_log(tmp_path: Path, ceiling: str, own: bool, private: bool) -> None:
    """They are told "just for you" in an ordinary turn. A viewer that shows it to the household would break that."""
    people = {"people": {"Kid": {"memory": True}}} if own else {}
    talk(tmp_path, ("Is the lamp glowing?", None), debug=ON, accounts={rig.ALICE: {"person": "Kid", "ceiling": ceiling}}, **people)
    assert [(t["mode"], t["private"]) for t in saved(tmp_path)] == [("normal", private)]


def test_nothing_is_saved_unless_asked_for(tmp_path: Path) -> None:
    talk(tmp_path, ("Is the lamp glowing?", None))
    assert not (tmp_path / "state" / "request-log").exists()


@pytest.mark.parametrize("hint", ["off_the_record", "guest"])
def test_a_turn_that_memory_may_not_keep_is_not_saved(tmp_path: Path, hint: str) -> None:
    talk(tmp_path, ("Is the secret lamp glowing?", hint), debug=ON)
    assert saved(tmp_path) == []


def test_off_the_record_words_do_not_reach_the_log_through_the_next_prompts(tmp_path: Path) -> None:
    later = [(f"Is lamp {n} glowing?", None) for n in range(MAX_HISTORY_TURNS + 1)]
    received = talk(tmp_path, ("Is the secret lamp glowing?", "off_the_record"), *later, debug=ON)
    assert "secret lamp" in json.dumps(received[2])  # the next prompt does repeat it
    assert "secret lamp" not in json.dumps(saved(tmp_path))
    assert [t["heard"] for t in saved(tmp_path)] == [later[-1][0]]  # saving starts again once it has left the window


def test_a_speaker_without_the_memory_permission_is_not_saved(tmp_path: Path) -> None:
    caps = [c.name for c in Cap if c.name and c is not Cap.MEMORY_WRITE]
    talk(tmp_path, ("Is the lamp glowing?", None), debug=ON, caps=caps)
    assert saved(tmp_path) == []


@pytest.mark.parametrize(("zone", "hint"), [('engine = "none"', None), ('engine = "log"\nallow_person_private = false', "private")])
def test_a_turn_that_the_memory_zone_refuses_is_not_saved(tmp_path: Path, zone: str, hint: str | None) -> None:
    (tmp_path / "people.toml").write_text(f'[people.alice]\nprofile = "adult"\nmatrix = ["{rig.ALICE}"]\n')
    place = "" if "none" in zone else f'[zones.home.location]\nkind = "local"\npath = "{tmp_path / "home.sqlite"}"\n'
    (tmp_path / "zones.toml").write_text(f'default_zone = "home"\n[zones.home]\nreaders = ["alice"]\n{zone}\n{place}')
    zones = {"zones_path": str(tmp_path / "zones.toml"), "people_path": str(tmp_path / "people.toml")}
    talk(tmp_path, ("Is the secret lamp glowing?", hint), debug=ON, memory=zones)
    assert saved(tmp_path) == []


def one_call(answer: Any, *, key: str) -> str:
    """One model call on its own. Returns what the log would hold of it."""
    server, cancel = rig.Server(lambda *_: answer), CancelHandle()
    cancel.trace = TurnTrace()
    try:
        list(AbortableOpenAIToolChat("m", f"{server.url}/v1", api_key=key).chat([{"role": "user", "content": "hi"}], [], cancel=cancel))
    except BrainError:
        pass
    [call] = cancel.trace.calls
    return json.dumps(call.as_dict())


@pytest.mark.parametrize("status", [401, 200])
def test_a_key_that_the_server_repeats_is_not_saved(status: int) -> None:
    said = one_call((status, json.dumps({"choices": [{"message": {"content": "hi"}}], "note": "key model-secret-key"})), key="model-secret-key")
    assert "note" in said and "<key>" in said and "model-secret-key" not in said


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_a_key_that_cannot_be_sent_is_not_saved(ending: str) -> None:
    said = one_call([("text", "hi")], key="model-secret-key" + ending)
    assert '"error": "ValueError"' in said and "model-secret-key" not in said


def test_a_line_ending_after_a_key_is_dropped(tmp_path: Path) -> None:
    talk(tmp_path, ("Is the lamp glowing?", None), debug=ON, llm_key="model-secret-key\r\n")
    [turn] = saved(tmp_path)
    assert turn["outcome"] == "complete" and "model-secret-key" not in json.dumps(turn)


def interrupted(tmp_path: Path, *, demote: bool) -> list[dict[str, Any]]:
    """One turn whose model stalls: the speaker is demoted meanwhile, or the turn runs into its deadline."""
    asked, go_on = threading.Event(), threading.Event()

    def model(_: Any) -> rig.Step:
        asked.set()
        go_on.wait(5)
        return [("text", "Too late.")]

    async def go() -> None:
        async with rig.voice_call(tmp_path, model, debug=ON, turn_deadline_s=8.0 if demote else 0.5,
                                  gateway={"demote_after_consecutive": 1}) as (call, _, _):
            await call._send({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Is the lamp glowing?",
                              "speaker": {"account": rig.ALICE}})
            assert await asyncio.to_thread(asked.wait, 5)
            if demote:
                await call._send({"type": "speaker.check", "turn_id": "t1", "account": rig.ALICE, "score": 0.0, "mixed": False})
            seen: list[dict[str, Any]] = []
            while not seen or seen[-1].get("type") != ("speaker.state" if demote else "reply.done"):
                seen.append(await call._recv())
            go_on.set()
            while demote and seen[-1].get("type") != "reply.done":
                seen.append(await call._recv())
            assert seen[-1]["reason"] != "complete"

    try:
        asyncio.run(go())
    finally:
        go_on.set()
    return saved(tmp_path)


def test_a_turn_whose_speaker_was_demoted_meanwhile_is_not_saved(tmp_path: Path) -> None:
    assert interrupted(tmp_path, demote=True) == []


def test_a_turn_that_ran_into_its_deadline_is_saved(tmp_path: Path) -> None:
    [turn] = interrupted(tmp_path, demote=False)
    assert turn["outcome"] == "timeout" and turn["heard"] == "Is the lamp glowing?" and len(turn["calls"]) == 1


def test_files_are_private_and_hold_no_credentials(tmp_path: Path) -> None:
    talk(tmp_path, ("Is the lamp glowing?", None), debug=ON, llm_key="model-secret-key")
    folder = tmp_path / "state" / "request-log"
    [file] = folder.iterdir()
    assert folder.stat().st_mode & 0o777 == 0o700 and file.stat().st_mode & 0o777 == 0o600
    assert "ha-secret-token" not in file.read_text() and "model-secret-key" not in file.read_text()


def test_old_day_files_are_deleted_and_nothing_else(tmp_path: Path) -> None:
    for name in ("requests-2026-01-01.jsonl", "requests-2026-01-03.jsonl", "notes.jsonl"):
        (tmp_path / name).write_text("{}\n")
    prune(tmp_path, 7, now=datetime(2026, 1, 9, tzinfo=UTC))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.jsonl", "requests-2026-01-03.jsonl"]


def test_old_files_expire_while_the_core_runs_and_nobody_speaks(tmp_path: Path) -> None:
    (tmp_path / "requests-2026-01-09.jsonl").write_text("{}\n")
    day = [datetime(2026, 1, 9, tzinfo=UTC)]
    expiry = Expiry(tmp_path, 7, every_s=0.01, now=lambda: day[0])
    expiry.start()
    time.sleep(0.05)
    assert list(tmp_path.iterdir())
    day[0] = datetime(2026, 1, 17, tzinfo=UTC)
    until = time.monotonic() + 5
    while list(tmp_path.iterdir()) and time.monotonic() < until:
        time.sleep(0.01)
    expiry.stop()
    assert not list(tmp_path.iterdir())


def test_the_folder_may_be_deleted_to_clear_the_log(tmp_path: Path) -> None:
    log = RequestLog(tmp_path / "r", keep_days=7)
    (tmp_path / "r").rmdir()
    log.write(TurnTrace(), heard="half an emoji \ud83d")
    assert len(list((tmp_path / "r").iterdir())) == 1


def test_a_folder_that_cannot_be_written_does_not_fail_the_turn(tmp_path: Path) -> None:
    log = RequestLog(tmp_path / "r", keep_days=7)
    (tmp_path / "r").chmod(0o000)
    try:
        log.write(TurnTrace(), heard="hello")
    finally:
        (tmp_path / "r").chmod(0o700)
    assert not list((tmp_path / "r").iterdir())


def test_a_full_day_stops_saving_and_the_next_day_starts_again(tmp_path: Path) -> None:
    day = [datetime(2026, 1, 9, tzinfo=UTC)]
    log = RequestLog(tmp_path / "r", keep_days=7, now=lambda: day[0], max_day_bytes=400)
    for _ in range(9):
        log.write(TurnTrace(), heard="x" * 100)
    first = (tmp_path / "r" / "requests-2026-01-09.jsonl").read_bytes()
    assert 0 < len(first) <= 400
    day[0] = datetime(2026, 1, 10, tzinfo=UTC)
    log.write(TurnTrace(), heard="again")
    assert (tmp_path / "r" / "requests-2026-01-10.jsonl").exists()


def test_a_call_that_never_ended_is_still_saved(tmp_path: Path) -> None:
    trace = TurnTrace()
    trace.start(model="local:m", url="http://x", body='{"a": 1}').heard(text="Half a")
    RequestLog(tmp_path / "r", keep_days=7).write(trace, heard="hello", outcome="timeout")
    [file] = (tmp_path / "r").iterdir()
    [call] = json.loads(file.read_text())["calls"]
    assert call["body"] == {"a": 1} and call["text"] == "Half a" and call["total_ms"] is None


def test_a_folder_others_can_read_is_refused(tmp_path: Path) -> None:
    (tmp_path / "r").mkdir(mode=0o755)
    with pytest.raises(PermissionError):
        RequestLog(tmp_path / "r", keep_days=7)


@pytest.mark.parametrize("debug", [[], {"save_request": True}, {"save_requests": "yes"}, {"keep_days": 0}, {"keep_days": 366}])
def test_a_wrong_debug_section_is_refused(tmp_path: Path, debug: Any) -> None:
    with pytest.raises(ValueError, match="debug"):
        parse_config({"version": 1, "state_dir": str(tmp_path), "devices": [], "llm": {"url": "http://x", "model": "m"},
                      "ha": {"url": "http://x"}, "debug": debug}, environ={})


def test_a_household_may_keep_guests_and_unrecognized_voices_for_debugging(tmp_path: Path) -> None:
    talk(tmp_path, ("Is the lamp glowing?", "guest"), ("Is the other lamp glowing?", None), debug=ON | {"save_everyone": True})
    assert [t["heard"] for t in saved(tmp_path)] == ["Is the lamp glowing?", "Is the other lamp glowing?"]
    assert all(t["reply"] for t in saved(tmp_path))


def test_keeping_everyone_still_keeps_nothing_said_off_the_record(tmp_path: Path) -> None:
    talk(tmp_path, ("Is the secret lamp glowing?", "off_the_record"), ("Is the lamp glowing?", "guest"),
         debug=ON | {"save_everyone": True})
    assert "secret lamp" not in json.dumps(saved(tmp_path))


def test_save_everyone_must_be_true_or_false() -> None:
    with pytest.raises(ValueError, match="save_everyone"):
        _parse_debug({"save_requests": True, "save_everyone": "yes"})


def test_keeping_everyone_does_not_let_off_the_record_words_through_a_later_prompt(tmp_path: Path) -> None:
    received = talk(tmp_path, ("Is the secret lamp glowing?", "off_the_record"), ("Is the lamp glowing?", None),
                    debug=ON | {"save_everyone": True})
    assert "secret lamp" in json.dumps(received[-1]) and "secret lamp" not in json.dumps(saved(tmp_path))


def test_keeping_everyone_still_leaves_out_what_a_memory_zone_refuses(tmp_path: Path) -> None:
    (tmp_path / "people.toml").write_text(f'[people.alice]\nprofile = "adult"\nmatrix = ["{rig.ALICE}"]\n')
    (tmp_path / "zones.toml").write_text('default_zone = "home"\n[zones.home]\nreaders = ["alice"]\nengine = "none"\n')
    zones = {"zones_path": str(tmp_path / "zones.toml"), "people_path": str(tmp_path / "people.toml")}
    talk(tmp_path, ("Is the secret lamp glowing?", None), debug=ON | {"save_everyone": True}, memory=zones)
    assert saved(tmp_path) == []


@pytest.mark.parametrize(("engine", "kept"), [("log", True), ("none", False)])
def test_a_guest_is_kept_for_debugging_only_where_the_zone_keeps_anything(tmp_path: Path, engine: str, kept: bool) -> None:
    (tmp_path / "people.toml").write_text(f'[people.alice]\nprofile = "adult"\nmatrix = ["{rig.ALICE}"]\n')
    location = "" if engine == "none" else f'[zones.home.location]\nkind = "local"\npath = "{tmp_path / "zone"}"\n'
    (tmp_path / "zones.toml").write_text(
        f'default_zone = "home"\n[zones.home]\nreaders = ["alice"]\nengine = "{engine}"\n{location}')
    zones = {"zones_path": str(tmp_path / "zones.toml"), "people_path": str(tmp_path / "people.toml")}
    talk(tmp_path, ("Is the lamp glowing?", "guest"), debug=ON | {"save_everyone": True}, memory=zones)
    assert bool(saved(tmp_path)) is kept


def test_usage_that_arrives_with_words_is_kept() -> None:
    """Some providers put the token and billing figures on a chunk that also carries text."""
    stream = "".join(f"data: {json.dumps(c)}\n\n" for c in (
        {"choices": [{"delta": {"content": "Hi."}}], "usage": {"prompt_tokens": 7, "billing_source": "go"}},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    )) + "data: [DONE]\n\n"

    class Events(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(stream.encode())

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Events)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cancel = CancelHandle()
    cancel.trace = TurnTrace()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        out = list(AbortableOpenAIToolChat("m", url).chat([{"role": "user", "content": "hi"}], [], cancel=cancel))
    finally:
        server.shutdown()
        server.server_close()
    assert out == [("text", "Hi.")]
    [call] = cancel.trace.calls
    assert call.as_dict()["text"] == "Hi." and "billing_source" in json.dumps(call.as_dict()["other"])
