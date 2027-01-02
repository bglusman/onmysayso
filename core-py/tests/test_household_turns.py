"""Real-entry-point tests: ``HouseholdBrain.reply`` per privacy mode and tier, against stub OpenAI-compatible servers.

Each test drives ``reply`` (the call ``web_client.server`` makes) with a real ``HouseholdConfig``, real SQLite state and
two HTTP stubs (local and hosted) that record every request body, so routing, offered tools, prompt contents and what
reached ``memory.sqlite`` are observed from outside rather than by calling helpers.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import http.server
import json
import re
import sqlite3
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from onmysayso_memory.memory import Viewer
from onmysayso_protocol import messages as m

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import access_for_turn  # noqa: E402
from onmysayso_voice.speakerid.access import PROFILES, Cap  # noqa: E402
from web_client.mock_brain import GUEST_MARKER  # noqa: E402
from household.brain import HouseholdBrain, _holds_private  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.llm import BrainError, CancelHandle, TurnCancelled  # noqa: E402
from household.timers import DeviceTimers, PersistentTimerScheduler  # noqa: E402

SECRET = "call the divorce lawyer"
# The stub turns ``TIMER @key`` into a timer whose label is LABELS[key]: the spoken text never carries the label, so
# an assert on the label can only be satisfied through the timer channel (Open items, list_timers), not history.
LABELS = {"@lawyer": SECRET, "@pasta": "boil the pasta"}


class Stub:
    """OpenAI-compatible chat stub. A user line ``TIMER <label>`` makes it call set_timer once; ``LIST`` calls list_timers."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.delay_after_tool = 0.0
        self.loop_calls = 0
        self.fail_after_tool = False
        self.fail_always = False
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
                stub.requests.append(body)
                msgs = body["messages"]
                user = next(x["content"] for x in reversed(msgs) if x["role"] == "user")
                after_tool = msgs[-1]["role"] == "tool"
                if after_tool and stub.delay_after_tool:
                    time.sleep(stub.delay_after_tool)
                if stub.fail_always or (after_tool and stub.fail_after_tool):
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                delta: dict[str, Any]
                if user.startswith("LOOP"):  # a model that keeps calling tools even on the last step
                    stub.loop_calls += 1
                    args = json.dumps({"seconds": 600, "label": f"loop{stub.loop_calls}"})
                    call = {"index": 0, "id": f"l{stub.loop_calls}", "function": {"name": "set_timer", "arguments": args}}
                    delta = {"tool_calls": [call]}
                elif not after_tool and user.startswith("CALL "):  # a model that calls a tool it was not offered
                    call = {"index": 0, "id": "c9", "function": {"name": user[5:], "arguments": '{"on": true}'}}
                    delta = {"tool_calls": [call]}
                elif not after_tool and user.startswith("TIMER "):
                    key = user[6:]
                    args = json.dumps({"seconds": 600, "label": LABELS.get(key, key)})
                    call = {"index": 0, "id": "c1", "function": {"name": "set_timer", "arguments": args}}
                    delta = {"tool_calls": [call]}
                elif not after_tool and user.startswith("SAYTIMER"):  # text, then a tool call, in one step
                    call = {"index": 0, "id": "c3", "function": {"name": "set_timer",
                            "arguments": json.dumps({"seconds": 60, "label": "tea"})}}
                    delta = {"content": "Setting it.", "tool_calls": [call]}
                elif not after_tool and user.startswith("LIST"):
                    call = {"index": 0, "id": "c2", "function": {"name": "list_timers", "arguments": "{}"}}
                    delta = {"tool_calls": [call]}
                else:
                    delta = {"content": "all done"}
                frame = f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(frame)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(frame)

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True

        self._srv = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}/v1"
        threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()

    def tools_per_request(self) -> list[set[str]]:
        return [{t["function"]["name"] for t in r.get("tools", [])} for r in self.requests]

    def tools(self) -> set[str]:
        return {t["function"]["name"] for r in self.requests for t in r.get("tools", [])}

    def text(self) -> str:
        return json.dumps(self.requests)


class _Conn:
    busy = False

    def __init__(self) -> None:
        self.sent: list[m.ServerMessage] = []

    async def send_msg(self, msg: m.ServerMessage) -> None:
        self.sent.append(msg)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


class Env:
    def __init__(self, tmp: Path, local: Stub, hosted: Stub, deadline: float = 5.0, prefer_hosted: bool = True) -> None:
        self.tmp, self.local, self.hosted = tmp, local, hosted
        self.cfg = parse_config({
            "version": 1,
            "state_dir": str(tmp / "state"),
            "turn_deadline_s": deadline,
            "devices": [
                {"device_id": "alice", "token_sha256": _sha("a"), "user": "Alice", "ceiling": "adult"},
                {"device_id": "kid", "token_sha256": _sha("k"), "user": "Sam", "ceiling": "child"},
                {"device_id": "teen", "token_sha256": _sha("t"), "user": "Tess", "ceiling": "teen"},
                {"device_id": "kitchen", "token_sha256": _sha("h"), "user": None, "ceiling": "household"},
            ],
            "llm": {"url": local.url, "model": "local"},
            "hosted": {"url": hosted.url, "model": "hosted", "prefer": prefer_hosted},
            "ha": {"url": "http://127.0.0.1:1", "dry_run": True},
        })
        self.brain = HouseholdBrain(self.cfg)
        self.conns: dict[str, _Conn] = {}

    async def turn(self, device_id: str, text: str, *, mode: str = "normal", guest_hint: bool = False) -> str:
        dev = self.cfg.web_devices()[device_id]
        conn = self.conns.setdefault(device_id, _Conn())
        out = [d async for d in self.brain.reply(
            conn=conn, device=dev, turn_id="t", text=text, mode=mode, guest=dev.guest or guest_hint, child=dev.child
        )]
        return "".join(out)

    def db_bytes(self) -> bytes:
        self.brain._memory_policy.flush()
        return b"".join(p.read_bytes() for p in sorted((self.tmp / "state").rglob("*")) if p.is_file())

    def events(self) -> list[tuple[str, str]]:
        self.brain._memory_policy.flush()
        with sqlite3.connect(self.tmp / "state" / "memory.sqlite") as raw:
            return [(str(r[0]), str(r[1])) for r in raw.execute("SELECT kind, text FROM events")]


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    local, hosted = Stub(), Stub()
    e = Env(tmp_path, local, hosted)
    try:
        yield e
    finally:
        asyncio.run(e.brain.shutdown())
        local.close()
        hosted.close()


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_normal_adult_turn_goes_hosted_with_full_tools_and_is_remembered(env: Env) -> None:
    async def go() -> str:
        await env.brain.startup()
        return await env.turn("alice", "what is up")

    assert run(go()) == "all done"
    assert len(env.hosted.requests) == 1 and env.local.requests == []
    assert {"office_light", "remember", "set_timer", "memory_search"} <= env.hosted.tools()
    assert ("utterance", "what is up") in env.events()


def test_a_just_for_me_turn_may_use_the_hosted_model_offers_no_network_tools_and_is_person_visible(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "private thing xyzzy", mode="private")

    run(go())
    assert len(env.hosted.requests) == 1 and env.local.requests == []
    assert not env.hosted.tools() & {"web_search", "fetch_url"}
    with sqlite3.connect(env.tmp / "state" / "memory.sqlite") as raw:
        env.brain._memory_policy.flush()
        rows = raw.execute("SELECT visibility FROM events WHERE text = 'private thing xyzzy'").fetchall()
    assert rows == [("person",)]


def test_off_the_record_turn_writes_nothing(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "off record plugh", mode="off_the_record")
        await env.turn("alice", "TIMER @lawyer", mode="off_the_record")

    run(go())
    assert env.hosted.requests  # off the record is about saving: the hosted model is still asked
    assert b"plugh" not in env.db_bytes() and SECRET.encode() not in env.db_bytes()
    assert env.events() == []


def test_guest_hint_on_adult_device_is_local_only_and_unremembered(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "guest says frotz", guest_hint=True)

    run(go())
    assert env.hosted.requests == [] and len(env.local.requests) == 1
    assert not env.local.tools() & {"remember", "memory_search", "forget"}  # the guest profile has no memory caps
    assert b"frotz" not in env.db_bytes()


def test_guest_device_reply_carries_the_guest_marker_and_stores_nothing(env: Env) -> None:
    async def go() -> str:
        await env.brain.startup()
        return await env.turn("kitchen", "hello kitchen xyzzy")

    out = run(go())
    assert out.endswith("all done")
    prefix = out.removesuffix("all done").lower()
    assert re.search(r"(won't|will not|don't|do not|cannot|can't)\s+remember", prefix), (
        f"guest prefix does not say the turn will not be remembered: {prefix!r}"
    )
    assert env.hosted.requests == [] and len(env.local.requests) == 1
    assert b"xyzzy" not in env.db_bytes()


@pytest.mark.parametrize("guest_hint", [False, True])
def test_shared_device_turn_withholds_memory_tools_with_or_without_a_guest_hint(env: Env, guest_hint: bool) -> None:
    """The device flag counts: the device's own guest flag must lower the turn's access, not only the client hint (D29)."""
    async def go() -> None:
        await env.brain.startup()
        await env.turn("kitchen", "hello shared plugh", guest_hint=guest_hint)

    run(go())
    assert env.hosted.requests == [] and len(env.local.requests) == 1
    assert not env.local.tools() & {"remember", "memory_search", "forget"}
    assert b"plugh" not in env.db_bytes()


def test_shared_device_with_an_attested_user_withholds_memory_tools(env: Env) -> None:
    """The device flag counts: a shared device that carries a named user (attestation) is still a guest turn; no memory tools."""
    async def go() -> None:
        await env.brain.startup()
        dev = dataclasses.replace(env.cfg.web_devices()["alice"], shared=True)
        assert dev.guest and dev.user == "Alice"
        conn = env.conns.setdefault("alice", _Conn())
        async for _ in env.brain.reply(
            conn=conn, device=dev, turn_id="t", text="attested shared frotz", mode="normal", guest=True, child=False
        ):
            pass

    run(go())
    assert env.hosted.requests == [] and len(env.local.requests) == 1
    assert not env.local.tools() & {"remember", "memory_search", "forget"}
    assert b"frotz" not in env.db_bytes()


def test_child_turn_is_local_with_timers_but_no_device_control_or_memory(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("kid", "hi from sam bloop")

    run(go())
    assert env.hosted.requests == []
    tools = env.local.tools()
    assert "set_timer" in tools and not tools & {"office_light", "ha_state", "remember", "memory_search", "web_search"}
    assert b"bloop" not in env.db_bytes()


# --------------------------------------------------------------------------------------------------- F1: timer labels


def test_off_the_record_timer_is_refused_and_never_stored(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "TIMER @lawyer", mode="off_the_record")
        await env.turn("alice", "what now")
    run(go())
    assert not env.brain.timers.remaining("alice", owner="alice")
    assert SECRET not in json.dumps(env.hosted.requests[-1])  # "what now", asked after the refused timer
    assert not _web(env.hosted.tools_per_request()[0])




def test_private_timer_is_refused_and_private_history_stays_local(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "private ZEBRA123", mode="private")
        await env.turn("alice", "TIMER @lawyer", mode="private")
        await env.turn("alice", "what now")
    run(go())
    assert not env.brain.timers.remaining("alice", owner="alice")
    later = json.dumps(env.hosted.requests[-1])  # "what now"
    assert "ZEBRA123" not in later and SECRET not in later




def test_text_before_a_tool_call_does_not_run_into_the_text_after_it(env: Env) -> None:
    """What is said before and after a tool call must not be spoken as one run-on."""
    async def go() -> str:
        await env.brain.startup()
        return await env.turn("alice", "SAYTIMER")

    assert run(go()) == "Setting it. all done"


def test_normal_timer_label_stays_household_visible(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "TIMER @pasta")
        await env.turn("alice", "what now")

    run(go())
    assert "boil the pasta" in env.hosted.requests[-1]["messages"][0]["content"]  # the Open items line


def test_timer_visibility_is_scoped_to_owner_and_device(tmp_path: Path) -> None:
    s = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: False)
    try:
        s.set_timer("d", 60, "alice timer", owner="alice")
        s.set_timer("d", 60, "bob timer", owner="bob")
        s.set_timer("other", 60, "other timer", owner="alice")
        assert [label for label, _ in s.remaining("d", owner="alice")] == ["alice timer"]
        assert [label for label, _ in s.remaining("d", owner="bob")] == ["bob timer"]
        assert s.cancel_all("d", owner="alice") == 1
        assert s.remaining("d", owner="bob") and s.remaining("other", owner="alice")
    finally:
        asyncio.run(s.shutdown())




# --------------------------------------------------------------------------------------------------- F12 / F15


class _DeadConn:
    busy = False

    async def send_msg(self, msg: m.ServerMessage) -> None:
        raise ConnectionError("gone")


def test_timer_whose_delivery_failed_everywhere_is_not_lost(tmp_path: Path) -> None:
    clock = [1000.0]

    async def case() -> None:
        s = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=lambda: clock[0], may_say_hosted=lambda: False)
        s.start(asyncio.get_running_loop())
        try:
            s.set_timer("d", 5, "tea", owner="alice")
            s.set_timer("d", 5, "eph", owner="alice", quiet=True)
            clock[0] += 10
            dead = _DeadConn()
            await s.register_connection("d", dead, owner=lambda: "alice")
            await s.deliver_due("d")
            with sqlite3.connect(tmp_path / "t.sqlite") as raw:
                assert raw.execute("SELECT fired FROM timers").fetchall() == [(0,), (0,)]
            assert s._conns.get("d") is None  # the dead connection was dropped
            good = _Conn()
            await s.register_connection("d", good, owner=lambda: "alice")
            await s.deliver_due("d")
            await s._try_fire(1, ignore_backoff=True)
            assert len(good.sent) == 2
            assert {getattr(n, "label", None) for n in good.sent} == {None, "tea"}
        finally:
            await s.shutdown()

    run(case())


def test_cancelled_turn_cannot_set_a_timer_and_loses_the_ones_it_made(tmp_path: Path) -> None:
    async def case() -> None:
        s = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: False)
        s.start(asyncio.get_running_loop())
        try:
            cancel = CancelHandle()
            dt = DeviceTimers(s, "d", owner="alice", cancel=cancel)
            dt.set(60, "first")
            assert dt.remaining()
            dt.rollback()
            assert dt.remaining() == []
            with pytest.raises(TurnCancelled):
                dt.set(60, "late")
        finally:
            await s.shutdown()
    run(case())




def test_timed_out_turn_removes_the_timer_it_set(tmp_path: Path) -> None:
    local, hosted = Stub(), Stub()
    hosted.delay_after_tool = local.delay_after_tool = 1.5
    e = Env(tmp_path, local, hosted, deadline=0.5)
    try:
        async def go() -> None:
            await e.brain.startup()
            with pytest.raises((TimeoutError, BrainError)):
                await e.turn("alice", "TIMER @lawyer")
            assert len(hosted.requests) == 2  # the tool ran, then the model call after it hung past the deadline

        run(go())
        assert e.brain.timers.remaining("alice", owner="alice") == []
    finally:
        asyncio.run(e.brain.shutdown())
        local.close()
        hosted.close()


# --------------------------------------------------------------------------------------------------- F13 / F14


@pytest.mark.parametrize(
    ("ceiling", "user"),
    [("household", "Alice"), ("guest", "Alice"), ("adult", None)],
)
def test_config_rejects_a_user_on_a_shared_ceiling_and_an_adult_without_one(ceiling: str, user: str | None) -> None:
    with pytest.raises(ValueError, match="ceiling"):
        parse_config({
            "version": 1, "state_dir": "x",
            "devices": [{"device_id": "d", "token_sha256": _sha("t"), "user": user, "ceiling": ceiling}],
            "llm": {"url": "http://127.0.0.1:1", "model": "m"}, "ha": {"url": "http://127.0.0.1:1"},
        })


@pytest.mark.parametrize("ceiling", ["household", "guest", "superadmin"])
def test_access_never_carries_a_person_for_shared_or_unknown_ceilings(ceiling: str) -> None:
    acc = access_for_turn(ceiling=ceiling, user="Alice", guest_hint=False)
    assert acc.person is None


@pytest.mark.parametrize("guest_hint", [False, True])
@pytest.mark.parametrize("ceiling", ["adult", "teen", "household", "guest"])
def test_shared_device_with_nobody_identified_gets_the_guest_caps_with_or_without_a_hint(
    ceiling: str, guest_hint: bool
) -> None:
    """Nobody identified on a shared device is a guest, never the device ceiling."""
    acc = access_for_turn(ceiling=ceiling, user=None, guest_hint=guest_hint)
    assert acc.person is None and acc.profile == "guest"
    expect = PROFILES["guest"] & PROFILES[ceiling]
    if ceiling == "teen":
        expect &= ~Cap.WEB_EGRESS
    assert acc.caps == expect
    assert not acc.allows(Cap.MEMORY_READ) and not acc.allows(Cap.MEMORY_WRITE)


def test_a_named_user_on_a_personal_device_keeps_the_ceiling() -> None:
    acc = access_for_turn(ceiling="adult", user="Alice", guest_hint=False)
    assert acc.profile == "adult" and acc.person == "Alice" and acc.allows(Cap.MEMORY_WRITE)


def test_reply_treats_a_shared_device_as_guest_even_if_the_caller_passes_guest_false(env: Env) -> None:
    """Defence in depth: ``reply`` ORs the device's own guest flag into the turn, whatever the caller passed."""
    async def go() -> str:
        await env.brain.startup()
        dev = env.cfg.web_devices()["kitchen"]
        assert dev.guest
        conn = env.conns.setdefault("kitchen", _Conn())
        out = [d async for d in env.brain.reply(
            conn=conn, device=dev, turn_id="t", text="caller forgot guest frotz", mode="normal", guest=False, child=False
        )]
        return "".join(out)

    out = run(go())
    assert out.startswith(GUEST_MARKER)  # the guest marker proves the turn ran as a guest
    assert env.hosted.requests == [] and len(env.local.requests) == 1
    assert not env.local.tools() & {"remember", "memory_search", "forget"}
    assert b"frotz" not in env.db_bytes()


# --------------------------------------------------------------------------------------------------- private context


def _web(tools: set[str]) -> set[str]:
    return tools & {"web_search", "fetch_url"}


def test_normal_turn_that_reads_private_content_is_offered_no_web_tools_and_its_reply_stays_private(
    tmp_path: Path,
) -> None:
    """Web tools are withheld while private or off-the-record content is in context (the local model could
    otherwise put it into a query). No preferred hosted endpoint, so the normal turn runs on the local model and its
    Viewer is local: it reads the person's private rows."""
    local, hosted = Stub(), Stub()
    e = Env(tmp_path, local, hosted, prefer_hosted=False)
    try:
        async def go() -> None:
            await e.brain.startup()
            await e.turn("alice", "normal before anything")  # control: nothing private yet
            await e.turn("alice", "my diagnosis is ZEBRA123", mode="private")
            await e.turn("alice", "off record detail", mode="off_the_record")
            await e.turn("alice", "what is the weather like")  # normal mode, reads the private history and timer

        run(go())
        per = local.tools_per_request()
        first, last = local.requests[0], local.requests[-1]
        assert _web(per[0]) == {"web_search", "fetch_url"}  # control: without private content web tools are offered
        assert "ZEBRA123" not in json.dumps(first)
        prompt = last["messages"][0]["content"]
        assert "ZEBRA123" in prompt  # positive control: private history is in the context
        assert _web(per[-1]) == set()
        assert hosted.requests == []
        # The reply may repeat private content: it is stored person-visible, so another viewer never sees it.
        e.brain._memory_policy.flush()
        with sqlite3.connect(tmp_path / "state" / "memory.sqlite") as raw:
            vis = raw.execute("SELECT visibility FROM events WHERE text = 'what is the weather like'").fetchall()
        assert vis == [("person",)]
    finally:
        asyncio.run(e.brain.shutdown())
        local.close()
        hosted.close()


def test_web_tools_are_withheld_when_private_history_is_in_context(tmp_path: Path) -> None:
    local, hosted = Stub(), Stub()
    e = Env(tmp_path, local, hosted, prefer_hosted=False)
    try:
        async def go() -> None:
            await e.brain.startup()
            await e.turn("alice", "private detail", mode="private")
            await e.turn("alice", "anything")

        run(go())
        assert _web(local.tools_per_request()[-1]) == set()
    finally:
        asyncio.run(e.brain.shutdown())
        local.close()
        hosted.close()


# --------------------------------------------------------------------------------------------------- step limit


def test_the_last_llm_step_is_offered_no_tools_and_a_tool_call_on_it_is_not_run(env: Env) -> None:
    """The final step answers without tools; a model that still returns a tool call there gets nothing dispatched."""
    async def go() -> str:
        await env.brain.startup()
        return await env.turn("alice", "LOOP")

    run(go())
    reqs = env.hosted.requests
    assert len(reqs) == 4  # max_steps
    assert all(r.get("tools") for r in reqs[:-1]) and not reqs[-1].get("tools")
    labels = [lab for lab, _ in env.brain.timers.remaining("alice", owner="alice")]
    assert sorted(labels) == ["loop1", "loop2", "loop3"]  # a fourth would mean a tool ran on the final step
    assert env.hosted.loop_calls == 4  # the stub did ask for a fourth


def test_a_turn_that_fails_after_a_tool_succeeded_loses_that_timer(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        env.hosted.fail_after_tool = env.local.fail_after_tool = True  # no fallback model either
        with pytest.raises(BrainError):
            await env.turn("alice", "TIMER @lawyer")

    run(go())
    assert env.brain.timers.remaining("alice", owner="alice") == []


@pytest.mark.parametrize("ceiling", ["adlut", "Superadmin"])
def test_config_rejects_a_mistyped_ceiling(ceiling: str) -> None:
    with pytest.raises(ValueError, match="unknown ceiling"):
        parse_config({
            "version": 1, "state_dir": "x",
            "devices": [{"device_id": "d", "token_sha256": _sha("t"), "user": "Alice", "ceiling": ceiling}],
            "llm": {"url": "http://127.0.0.1:1", "model": "m"}, "ha": {"url": "http://127.0.0.1:1"},
        })


def test_config_rejects_a_blank_user() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        parse_config({
            "version": 1, "state_dir": "x",
            "devices": [{"device_id": "d", "token_sha256": _sha("t"), "user": "  ", "ceiling": "adult"}],
            "llm": {"url": "http://127.0.0.1:1", "model": "m"}, "ha": {"url": "http://127.0.0.1:1"},
        })


def test_endpoint_refuses_config_together_with_fixture_devices_or_time_scale() -> None:
    import endpoint

    for extra in (["--fixture-devices"], ["--time-scale", "5"]):
        with pytest.raises(SystemExit):
            endpoint.main(["--config", "hh.json", *extra])


def test_guest_timer_label_is_never_written_to_disk(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("kitchen", "TIMER @lawyer")  # shared device: a guest turn
        await env.turn("alice", "TIMER @pasta", guest_hint=True)

    run(go())
    assert b"divorce lawyer" not in env.db_bytes() and b"boil the pasta" not in env.db_bytes()


def test_a_timer_whose_delivery_task_is_cancelled_mid_send_is_not_lost(tmp_path: Path) -> None:
    class _SlowConn:
        busy = False

        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def send_msg(self, msg: m.ServerMessage) -> None:
            self.started.set()
            await asyncio.sleep(30)

    clock = [1000.0]

    async def case() -> None:
        s = PersistentTimerScheduler(tmp_path / "t.sqlite", clock=lambda: clock[0], may_say_hosted=lambda: False)
        s.start(asyncio.get_running_loop())
        try:
            s.set_timer("d", 5, "tea", owner="alice")
            clock[0] += 10
            slow = _SlowConn()
            s._conns["d"] = [slow]  # type: ignore[attr-defined]
            s._connection_owner[id(slow)] = lambda: "alice"
            task = asyncio.create_task(s._try_fire(1))
            await asyncio.wait_for(slow.started.wait(), 2)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            with sqlite3.connect(tmp_path / "t.sqlite") as raw:
                assert raw.execute("SELECT fired FROM timers").fetchall() == [(0,)]
        finally:
            await s.shutdown()

    run(case())


# --------------------------------------------------------------------------------------------------- _holds_private


class _Mem:
    """Memory view whose answers depend on the viewer: ``private`` content only for a local viewer, ``guest`` content
    for a guest viewer, household content otherwise. Records every search so a guest search can be caught."""

    def __init__(self, *, profile: bool = False, items: bool = False, recent: bool = False, hits: bool = False) -> None:
        self.on = {"profile": profile, "items": items, "recent": recent, "hits": hits}
        self.searched_as: list[Viewer] = []

    def _base(self, v: Viewer) -> str:
        return "guest-data" if v.guest else "household-data"

    def profile(self, v: Viewer) -> str:
        return self._base(v) + (" +secret" if self.on["profile"] and v.local else "")

    def open_items(self, v: Viewer) -> list[str]:
        return [self._base(v)] + (["secret timer"] if self.on["items"] and v.local else [])

    def recent(self, v: Viewer, n: int | None = None) -> list[Any]:
        evs = [_ev(self._base(v))] + ([_ev("secret turn")] if self.on["recent"] and v.local else [])
        return evs

    def search(self, query: str, v: Viewer, scope: str = "person", limit: int = 5) -> list[Any]:
        self.searched_as.append(v)
        return [_ev(self._base(v))] + ([_ev("secret hit")] if self.on["hits"] and v.local else [])


def _ev(text: str) -> Any:
    from onmysayso_memory.memory import Event

    return Event(session_id="s", said_by="Alice", kind="utterance", text=text)


@pytest.mark.parametrize("channel", ["profile", "items", "recent", "hits"])
def test_each_memory_channel_alone_makes_a_local_turn_private(channel: str) -> None:
    mem = _Mem(**{channel: True})
    assert _holds_private(mem, Viewer("Alice", local=True), "q")
    assert not _holds_private(_Mem(), Viewer("Alice", local=True), "q")  # control: nothing private anywhere


def test_a_hosted_viewer_holds_nothing_private() -> None:
    mem = _Mem(profile=True, items=True, recent=True, hits=True)
    assert not _holds_private(mem, Viewer("Alice", local=False), "q")


def test_a_guest_turn_is_compared_with_a_guest_baseline_and_never_searches() -> None:
    mem = _Mem(hits=True)
    guest = Viewer("household", local=True, guest=True)
    assert not _holds_private(mem, guest, "q")  # guest-visible data only: a household baseline would differ
    assert mem.searched_as == []  # a guest turn never runs the memory search
    assert _holds_private(_Mem(recent=True), guest, "q")  # and a guest-visible private row still counts


def test_a_failing_hosted_model_falls_back_to_the_local_one(env: Env) -> None:
    async def go() -> str:
        await env.brain.startup()
        env.hosted.fail_always = True
        return await env.turn("alice", "hello there")

    assert run(go()) == "all done"
    assert len(env.hosted.requests) == 1 and len(env.local.requests) == 1


# --------------------------------------------------------------------------------------------------- privacy floor


@pytest.mark.parametrize(("ceiling", "user", "hosted"), [
    ("teen", "Tess", False), ("child", "Sam", False), ("unknown", "Pat", False),
    ("adult", "Alice", True), ("household", None, False), ("guest", None, False),
])
def test_tier_cannot_raise_hosted_authority(ceiling: str, user: str | None, hosted: bool) -> None:
    from household.policy import decide_turn

    decision = decide_turn(ceiling=ceiling, user=user, mode="normal", guest_hint=False)
    assert decision.hosted_allowed is hosted


def test_teen_normal_turn_is_private_local_without_web_tools_and_person_visible(env: Env) -> None:
    """The shim's rule (AccessPolicy.privacy_floor): a tier without hosted models runs at least private."""
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "control turn")  # control: an adult normal turn offers web tools
        await env.turn("teen", "my crush is ZEBRA123")

    run(go())
    assert {"web_search", "fetch_url"} <= env.hosted.tools()  # control
    assert len(env.local.requests) == 1 and not _web(env.local.tools_per_request()[0])
    env.brain._memory_policy.flush()
    with sqlite3.connect(env.tmp / "state" / "memory.sqlite") as raw:
        vis = raw.execute("SELECT visibility FROM events WHERE text = 'my crush is ZEBRA123'").fetchall()
    assert vis == [("person",)]


# --------------------------------------------------------------------------------------------------- history to hosted


def test_private_off_the_record_and_guest_turn_text_never_reaches_a_later_hosted_turn(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "private ZEBRA111", mode="private")
        await env.turn("alice", "otr ZEBRA222", mode="off_the_record")
        await env.turn("alice", "guest ZEBRA333", guest_hint=True)
        await env.turn("alice", "what now")  # normal: hosted
        await env.turn("alice", "again", mode="private")  # control: the private tier does read its own history

    run(go())
    later = json.dumps(env.hosted.requests[-2:])  # "what now" and "again", each asked of the hosted model
    assert "what now" in later and "again" in later and env.local.requests  # the guest's own turn stayed home
    assert not any(k in later for k in ("ZEBRA111", "ZEBRA222", "ZEBRA333"))
    assert ("utterance", "private ZEBRA111") in env.events()  # positive control: it is saved, and still not sent again


# --------------------------------------------------------------------------------------------------- timer visibility


def test_guest_timer_label_is_redacted_on_later_turns(env: Env) -> None:
    async def go() -> None:
        await env.brain.startup()
        await env.turn("alice", "TIMER @pasta", guest_hint=True)
        await env.turn("alice", "check", guest_hint=True)
        await env.turn("alice", "check")
    run(go())
    assert "boil the pasta" not in json.dumps(env.local.requests[-1]["messages"][0])
    assert "boil the pasta" not in json.dumps(env.hosted.requests)
    assert b"boil the pasta" not in env.db_bytes()




def test_timer_on_a_turn_that_reads_private_content_is_set_without_its_label(tmp_path: Path) -> None:
    local, hosted = Stub(), Stub()
    e = Env(tmp_path, local, hosted, prefer_hosted=False)
    try:
        async def go() -> None:
            await e.brain.startup()
            await e.turn("alice", "private ZEBRA123", mode="private")
            await e.turn("alice", "TIMER @pasta")
        run(go())
        assert [label for label, _ in e.brain.timers.remaining("alice", owner="alice")] == ["10 minutes"]
        assert [r[0] for r in e.brain.timers._db.execute("SELECT label FROM timers")] == ["10 minutes"]
        assert not _web(local.tools_per_request()[-1])
    finally:
        asyncio.run(e.brain.shutdown())
        local.close()
        hosted.close()




# --------------------------------------------------------------------------------------------------- dispatch denial


@pytest.mark.parametrize(("device", "tool", "refusal"), [
    ("kid", "office_light", "refused: office_light is not permitted for this turn"),
    ("kid", "remember", "refused: remember is not permitted for this turn"),
    ("kitchen", "remember", "refused: remember is not permitted for this turn"),
    ("alice", "no_such_tool", "error: unknown tool 'no_such_tool'"),
])
def test_a_tool_the_model_calls_without_being_offered_it_is_refused_at_dispatch(
    env: Env, device: str, tool: str, refusal: str
) -> None:
    """Call-time check through the real entry point: the offered list is not the only gate."""
    async def go() -> None:
        await env.brain.startup()
        await env.turn(device, "CALL " + tool)

    run(go())
    stub = env.hosted if device == "alice" else env.local  # alice's normal turn is hosted
    offered = {t["function"]["name"] for t in stub.requests[0].get("tools", [])}
    assert tool not in offered  # the model asked for a tool it was not offered
    tool_msgs = [m["content"] for r in stub.requests for m in r["messages"] if m["role"] == "tool"]
    assert set(tool_msgs) == {refusal}  # dispatch refused it every time (nothing ran)


def test_timer_cancellation_commits_only_on_success(tmp_path):
    scheduler = PersistentTimerScheduler(tmp_path / "timers.sqlite", may_say_hosted=lambda: False)
    try:
        original = DeviceTimers(scheduler, "device", owner="alice")
        original.set(300, "pasta")
        cancel = CancelHandle()
        turn = DeviceTimers(scheduler, "device", owner="alice", cancel=cancel)
        assert turn.cancel_label("pasta") == 1
        turn.set(600, "pasta")
        assert len(turn.remaining()) == 1
        turn.rollback()
        assert len(original.remaining()) == 1
        assert original.remaining()[0][1] <= 300
        turn = DeviceTimers(scheduler, "device", owner="alice", cancel=CancelHandle())
        assert turn.cancel_all() == 1
        turn.commit()
        assert original.remaining() == []
    finally:
        asyncio.run(scheduler.shutdown())


def test_teen_guest_hint_cannot_restore_web_egress():
    from household.policy import decide_turn
    from onmysayso_voice.speakerid.access import Cap

    normal = decide_turn(ceiling="teen", user="Teen", mode="normal", guest_hint=False)
    hinted = decide_turn(ceiling="teen", user="Teen", mode="normal", guest_hint=True)
    assert not normal.allows(Cap.WEB_EGRESS)
    assert not hinted.allows(Cap.WEB_EGRESS)
    assert hinted.access.caps & ~normal.access.caps == Cap.NONE
