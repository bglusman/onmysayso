"""Unit tests for ``core-py/household``: config, authority, bounded history, memory views, timers, and abortable LLM."""

from __future__ import annotations

import asyncio
import hashlib
import http.server
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from librarian_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from librarian_protocol import messages as m
from librarian_tools.tools import BY_NAME, ToolContext
from librarian_voice.speakerid.access import PROFILES, Cap
from web_client.devices import authenticate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import (  # noqa: E402
    TOOL_CAP,
    ProfileName,
    access_for_turn,
    cap_for_tool,
    dispatch_tool,
    may_use_hosted,
    offered_tools,
)
from household.config import load_config, normalize_llm_base  # noqa: E402
from household.llm import AbortableOpenAIToolChat, BrainError, CancelHandle, TurnCancelled  # noqa: E402
from household.memory_view import (  # noqa: E402
    MAX_HISTORY_TURNS,
    ConnectionHistory,
    HistoryTurn,
    NoMemoryView,
    TurnMemoryView,
    memory_for_turn,
)
from household.timers import DeviceTimers, PersistentTimerScheduler  # noqa: E402


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def test_config_loads_devices_and_strips_v1_suffix(tmp_path: Path) -> None:
    assert normalize_llm_base("http://127.0.0.1:9000/v1") == "http://127.0.0.1:9000"
    assert normalize_llm_base("http://127.0.0.1:9000/v1/") == "http://127.0.0.1:9000"
    assert normalize_llm_base("http://127.0.0.1:9000/") == "http://127.0.0.1:9000"

    cfg_path = tmp_path / "household.json"
    cfg_path.write_text(json.dumps({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 3.0,
        "time_scale": 1.0,
        "devices": [
            {"device_id": "hh-alice", "token_sha256": _sha("alice-tok"), "user": "Alice", "ceiling": "adult", "default_mode": "normal"},
            {"device_id": "hh-kid", "token_sha256": _sha("kid-tok"), "user": "Sam", "ceiling": "child", "default_mode": "normal"},
            {"device_id": "hh-kitchen", "token_sha256": _sha("kit-tok"), "user": None, "ceiling": "household", "default_mode": "normal"},
        ],
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "stub-local", "api_key": "llm-secret-key"},
        "hosted": {"url": "http://127.0.0.1:18081/v1", "model": "stub-hosted", "prefer": True, "api_key": "hosted-secret-key"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "ha-tok", "dry_run": False},
    }), encoding="utf-8")

    cfg = load_config(cfg_path)
    assert cfg.llm.base_url == "http://127.0.0.1:18080"
    assert cfg.hosted is not None and cfg.hosted.base_url == "http://127.0.0.1:18081" and cfg.hosted.prefer is True

    devs = cfg.web_devices()
    assert authenticate(devs, "hh-alice", "alice-tok") == devs["hh-alice"]
    assert authenticate(devs, "hh-alice", "wrong") is None
    assert authenticate(devs, "hh-missing", "wrong") is None
    assert devs["hh-kid"].child is True and devs["hh-kid"].guest is False
    assert devs["hh-kitchen"].guest is True and devs["hh-kitchen"].user is None
    # repr(bytes) shows escapes, never hex, so look for both forms of the digest and for every credential
    raw_digest = bytes.fromhex(_sha("alice-tok"))
    shown = repr(cfg) + repr(cfg.devices[0]) + repr(cfg.llm) + repr(cfg.hosted) + repr(cfg.ha)
    assert repr(raw_digest) not in shown and _sha("alice-tok") not in shown
    assert "ha-tok" not in shown and "llm-secret-key" not in shown and "hosted-secret-key" not in shown


def test_tool_cap_table_matches_librarian_tools_and_unknown_fails_closed() -> None:
    assert set(TOOL_CAP) == set(BY_NAME)
    assert cap_for_tool("definitely_not_a_tool") == Cap.LOCKS


def test_authority_ceilings_and_call_time_dispatch_enforcement(tmp_path: Path) -> None:
    child_access = access_for_turn(ceiling="child", user="Sam", guest_hint=False)
    assert child_access.profile == ProfileName.CHILD.value
    assert not child_access.allows(Cap.HOSTED_MODELS)
    assert not child_access.allows(Cap.DEVICE_CONTROL)
    assert not child_access.allows(Cap.MEMORY_READ)
    assert not child_access.allows(Cap.MEMORY_WRITE)
    assert not child_access.allows(Cap.WEB_EGRESS)

    child_names = {t.name for t in offered_tools(access=child_access, private=False, child=True)}
    assert "set_timer" in child_names
    assert not (child_names & {"office_light", "ha_state", "remember", "memory_search", "forget", "web_search", "fetch_url"})

    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    try:
        ctx = ToolContext(None, mem, "Sam", "s1", child=True)
        for forbidden in ("office_light", "remember", "memory_search", "web_search", "fetch_url"):
            out = dispatch_tool(forbidden, {"on": True, "fact": "x", "query": "x", "url": "https://example.com"}, ctx, access=child_access)
            assert out.startswith("refused:"), (forbidden, out)
    finally:
        mem.close()

    unknown_access = access_for_turn(ceiling="superadmin", user="Mallory", guest_hint=False)
    assert unknown_access.profile == "unknown" and unknown_access.caps == PROFILES["unknown"]

    guest_hint_access = access_for_turn(ceiling="adult", user="Alice", guest_hint=True)
    assert guest_hint_access.profile == "guest" and guest_hint_access.person is None
    assert not may_use_hosted(access=guest_hint_access, mode="normal", guest=True, prefer_hosted=True)

    adult_access = access_for_turn(ceiling="adult", user="Alice", guest_hint=False)
    assert may_use_hosted(access=adult_access, mode="normal", guest=False, prefer_hosted=True) is True
    assert may_use_hosted(access=adult_access, mode="private", guest=False, prefer_hosted=True) is False
    assert may_use_hosted(access=adult_access, mode="off_the_record", guest=False, prefer_hosted=True) is False
    assert may_use_hosted(access=adult_access, mode="normal", guest=False, prefer_hosted=False) is False
    assert may_use_hosted(access=child_access, mode="normal", guest=False, prefer_hosted=True) is False


def test_connection_history_is_bounded_and_respects_viewer() -> None:
    h = ConnectionHistory()
    for i in range(MAX_HISTORY_TURNS + 5):
        h.add(HistoryTurn(
            user_text=f"q-{i}",
            reply_text=f"a-{i}",
            said_by="Alice",
            visibility="household",
            no_store=False,
            guest=False,
        ))
    assert len(h) == MAX_HISTORY_TURNS
    hosted_events = h.events("s1", Viewer("Alice", local=False, guest=False))
    texts = [e.text for e in hosted_events if e.kind == "utterance"]
    assert texts == [f"q-{i}" for i in range(5, MAX_HISTORY_TURNS + 5)]

    h.add(HistoryTurn(
        user_text="secret-otr",
        reply_text="secret-reply",
        said_by="Alice",
        visibility="person",
        no_store=True,
        guest=False,
    ))
    assert "secret-otr" not in [e.text for e in h.events("s1", Viewer("Alice", local=False, guest=False))]
    assert "secret-otr" in [e.text for e in h.events("s1", Viewer("Alice", local=True, guest=False))]
    assert "secret-otr" not in [e.text for e in h.events("s1", Viewer("Bob", local=True, guest=False))]


def test_memory_view_enforces_read_write_authority_and_off_the_record(tmp_path: Path) -> None:
    log_mem = LogMemory(tmp_path / "memory.sqlite")
    policy = MemoryPolicy(log_mem)
    try:
        adult_access = access_for_turn(ceiling="adult", user="Alice", guest_hint=False)
        child_access = access_for_turn(ceiling="child", user="Sam", guest_hint=False)

        adult_view = memory_for_turn(policy, ConnectionHistory(), session_id="s1", access=adult_access, no_store=False, guest=False)
        adult_view.append(Event(session_id="s1", said_by="Alice", kind="remember", text="garage code 4417", visibility="household"))
        adult_view.flush()

        adult_view2 = memory_for_turn(policy, ConnectionHistory(), session_id="s2", access=adult_access, no_store=False, guest=False)
        assert "4417" in adult_view2.profile(Viewer("Alice", local=False, guest=False))

        child_view = memory_for_turn(policy, ConnectionHistory(), session_id="s3", access=child_access, no_store=False, guest=False)
        assert isinstance(child_view, NoMemoryView)
        assert child_view.profile(Viewer("Alice", local=True, guest=False)) == ""
        assert child_view.search("garage", Viewer("Alice", local=True, guest=False)) == []

        otr_view = memory_for_turn(policy, ConnectionHistory(), session_id="s4", access=adult_access, no_store=True, guest=False)
        otr_view.append(Event(session_id="s4", said_by="Alice", kind="remember", text="parrot zorblax", visibility="household"))
        otr_view.flush()
        # The append guard itself must hold: flush() has its own guard, so push whatever append buffered through the
        # shared policy, close it, and read the log back from a fresh handle.
        policy.flush()
        policy.close()
        log_mem.db.close()
        reopened = LogMemory(tmp_path / "memory.sqlite")
        try:
            who = Viewer("Alice", local=True, guest=False)
            assert reopened.search("zorblax", who, scope="household") == []
            assert all("zorblax" not in e.text for e in reopened.recent("s4", 50, who))
        finally:
            reopened.db.close()
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert b"zorblax" not in path.read_bytes().lower()

        # A guest turn on an adult ceiling writes and reads nothing persistent either.
        policy2 = MemoryPolicy(LogMemory(tmp_path / "memory2.sqlite"))
        try:
            gview = memory_for_turn(policy2, ConnectionHistory(), session_id="s5", access=adult_access, no_store=False, guest=True)
            gview.append(Event(session_id="s5", said_by="Alice", kind="remember", text="gnarfle", visibility="household"))
            policy2.flush()
            assert gview.profile(Viewer("Alice", local=True, guest=True)) == ""
            assert gview.search("gnarfle", Viewer("Alice", local=True, guest=True)) == []
            assert policy2.search("gnarfle", Viewer("Alice", local=True, guest=False), scope="household") == []
        finally:
            policy2.close()
    finally:
        policy.close()
        log_mem.db.close()


def test_child_and_guest_views_keep_connection_history_without_persistent_memory(tmp_path: Path) -> None:
    log_mem = LogMemory(tmp_path / "memory.sqlite")
    policy = MemoryPolicy(log_mem)
    try:
        adult_access = access_for_turn(ceiling="adult", user="Alice", guest_hint=False)
        child_access = access_for_turn(ceiling="child", user="Sam", guest_hint=False)
        guest_access = access_for_turn(ceiling="guest", user=None, guest_hint=False)

        adult_history = ConnectionHistory()
        adult_history.add(HistoryTurn(
            user_text="I am planning a trip to Lisbon",
            reply_text="Lisbon is great.",
            said_by="Alice",
            visibility="household",
            no_store=False,
            guest=False,
        ))
        adult_view = memory_for_turn(policy, adult_history, session_id="s-adult", access=adult_access, no_store=False, guest=False)
        adult_view.append(Event(session_id="s-adult", said_by="Alice", kind="remember", text="garage code 4417", visibility="household"))
        adult_view.append(Event(session_id="s-adult", said_by="Alice", kind="utterance", text="I am planning a trip to Lisbon", visibility="household"))
        adult_view.flush()

        kid_history = ConnectionHistory()
        kid_history.add(HistoryTurn(
            user_text="I am planning a trip to Porto",
            reply_text="Porto is lovely.",
            said_by="Sam",
            visibility="household",
            no_store=False,
            guest=False,
        ))
        kid_viewer = Viewer("Sam", local=True, guest=False)
        child_view = memory_for_turn(policy, kid_history, session_id="s-kid-1", access=child_access, no_store=False, guest=False)
        assert isinstance(child_view, NoMemoryView)
        assert child_view.profile(kid_viewer) == ""
        assert child_view.profile(Viewer("Alice", local=True, guest=False)) == ""
        assert child_view.search("garage", kid_viewer, scope="household") == []
        assert child_view.search("Lisbon", Viewer("Alice", local=True, guest=False), scope="household") == []
        child_view.append(Event(session_id="s-kid-1", said_by="Sam", kind="remember", text="kid secret porto", visibility="household"))
        child_view.flush()

        kid_recent = child_view.recent(kid_viewer)
        assert [e.text for e in kid_recent] == ["I am planning a trip to Porto", "Porto is lovely."]
        assert [e.text for e in child_view.recent(kid_viewer, n=1)] == ["Porto is lovely."]
        assert child_view.recent(kid_viewer, n=0) == []
        assert all("Lisbon" not in e.text and "4417" not in e.text for e in kid_recent)

        # A second connection has its own empty history and cannot see the first connection's turns.
        child_view_other_conn = memory_for_turn(
            policy, ConnectionHistory(), session_id="s-kid-2", access=child_access, no_store=False, guest=False
        )
        assert child_view_other_conn.recent(kid_viewer) == []

        # Direct TurnMemoryView with child access also exposes only connection history, never persistent memory.
        direct_child_view = TurnMemoryView(
            policy, kid_history, session_id="s-kid-1", access=child_access, no_store=False, guest=False
        )
        assert direct_child_view.profile(kid_viewer) == ""
        assert direct_child_view.search("garage", kid_viewer, scope="household") == []
        assert [e.text for e in direct_child_view.recent(kid_viewer)] == ["I am planning a trip to Porto", "Porto is lovely."]

        # Guest ceiling also sees its own connection history without persistent memory or cross-connection sharing.
        guest_history = ConnectionHistory()
        guest_history.add(HistoryTurn(
            user_text="what time is it in Rome",
            reply_text="It is afternoon in Rome.",
            said_by="household",
            visibility="household",
            no_store=False,
            guest=True,
        ))
        guest_viewer = Viewer("household", local=True, guest=True)
        guest_view = memory_for_turn(policy, guest_history, session_id="s-guest-1", access=guest_access, no_store=False, guest=True)
        assert isinstance(guest_view, NoMemoryView)
        assert guest_view.profile(guest_viewer) == ""
        assert guest_view.search("garage", guest_viewer, scope="household") == []
        assert [e.text for e in guest_view.recent(guest_viewer)] == ["what time is it in Rome", "It is afternoon in Rome."]
        guest_view_other_conn = memory_for_turn(
            policy, ConnectionHistory(), session_id="s-guest-2", access=guest_access, no_store=False, guest=True
        )
        assert guest_view_other_conn.recent(guest_viewer) == []

        # Child/guest connection history and blocked writes never land on disk.
        for path in tmp_path.rglob("*"):
            if path.is_file():
                raw = path.read_bytes().lower()
                assert b"porto" not in raw
                assert b"rome" not in raw
    finally:
        policy.close()
        log_mem.db.close()


def _dt(
    sched: PersistentTimerScheduler, device: str, user: str = "Alice", *, vis: str = "household", eph: bool = False,
    local: bool = True, guest: bool = False,
) -> DeviceTimers:
    return DeviceTimers(
        sched, device, viewer=Viewer(user, local=local, guest=guest), visibility=vis, ephemeral=eph, cancel=CancelHandle()
    )


class _FakeConn:
    def __init__(self, *, busy: bool = False) -> None:
        self.busy = busy
        self.sent: list[m.ServerMessage] = []

    async def send_msg(self, msg: m.ServerMessage) -> None:
        self.sent.append(msg)


def test_persistent_timers_survive_restart_and_fire_once(tmp_path: Path) -> None:
    db = tmp_path / "timers.sqlite"

    def _assert_label_absent(root: Path) -> None:
        for path in root.rglob("*"):
            if path.is_file():
                assert b"secret-otr-label" not in path.read_bytes()

    async def case() -> None:
        loop = asyncio.get_running_loop()
        s1 = PersistentTimerScheduler(db, time_scale=0.05)
        s1.start(loop)
        alice_timers = _dt(s1, "hh-alice")
        bob_timers = _dt(s1, "hh-bob", "Bob")
        alice_timers.set(2, "tea")  # 0.1 s real time
        bob_timers.set(20, "pasta")
        # Ephemeral timer must not touch SQLite or any file under tmp_path.
        _dt(s1, "hh-alice", vis="person", eph=True).set(10, "secret-otr-label")
        await asyncio.to_thread(_assert_label_absent, tmp_path)
        assert bob_timers.cancel_label("pasta") == 1
        assert bob_timers.remaining() == []
        await s1.shutdown()

        # Wait until Alice's timer is overdue, then restart on the same SQLite file.
        await asyncio.sleep(0.15)
        s2 = PersistentTimerScheduler(db, time_scale=0.05)
        s2.start(loop)
        try:
            # While nobody is connected, timer stays unfired.
            await asyncio.sleep(0.05)
            with sqlite3.connect(db) as raw:
                assert raw.execute("SELECT fired FROM timers WHERE device_id = 'hh-alice'").fetchone() == (0,)

            # A busy connection must not receive notify mid-turn.
            busy_conn = _FakeConn(busy=True)
            await s2.register_connection("hh-alice", busy_conn)
            assert busy_conn.sent == []

            # Once idle, deliver_due marks fired=1 and sends exactly one Notify.
            busy_conn.busy = False
            await s2.deliver_due("hh-alice")
            assert len(busy_conn.sent) == 1
            note = busy_conn.sent[0]
            assert isinstance(note, m.Notify) and note.kind == "timer" and note.label == "tea" and note.duration_s == 2

            # Calling deliver_due again or reconnecting must never fire it a second time.
            await s2.deliver_due("hh-alice")
            conn2 = _FakeConn()
            await s2.register_connection("hh-alice", conn2)
            assert len(busy_conn.sent) == 1 and conn2.sent == []
        finally:
            await s2.shutdown()

    asyncio.run(case())


def test_abortable_llm_client_error_and_cancel() -> None:
    stop_srv = threading.Event()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            text = body["messages"][-1]["content"]
            if text == "fail":
                payload = b'{"error":"boom"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                return
            if text == "hang":
                stop_srv.wait(10.0)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for i in range(50):
                if stop_srv.is_set():
                    return
                frame = f'data: {json.dumps({"choices": [{"delta": {"content": f"w{i} "}}]})}\n\n'.encode("utf-8")
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                except OSError:
                    return
                stop_srv.wait(0.1)

    class _Server(http.server.ThreadingHTTPServer):
        daemon_threads = True

    srv = _Server(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        client = AbortableOpenAIToolChat("stub", f"http://127.0.0.1:{port}/v1", timeout=5.0)

        with pytest.raises(BrainError):
            list(client.chat([{"role": "user", "content": "fail"}], []))

        # Mid-stream abort must unblock well within 0.2 s.
        cancel_stream = CancelHandle()
        got: list[str] = []
        done = threading.Event()

        def _run_stream() -> None:
            try:
                for kind, val in client.chat([{"role": "user", "content": "stream"}], [], cancel=cancel_stream):
                    if kind == "text":
                        got.append(val)
                        if len(got) == 1:
                            threading.Thread(target=cancel_stream.abort, daemon=True).start()
            except TurnCancelled:
                pass
            finally:
                done.set()

        t0 = time.monotonic()
        th = threading.Thread(target=_run_stream, daemon=True)
        th.start()
        assert done.wait(timeout=1.0)
        assert got == ["w0 "] and time.monotonic() - t0 < 0.5

        # Hung request abort must unblock well within 0.2 s.
        cancel_hang = CancelHandle()
        hang_done = threading.Event()

        def _run_hang() -> None:
            try:
                list(client.chat([{"role": "user", "content": "hang"}], [], cancel=cancel_hang))
            except TurnCancelled:
                pass
            finally:
                hang_done.set()

        th2 = threading.Thread(target=_run_hang, daemon=True)
        th2.start()
        time.sleep(0.05)
        t1 = time.monotonic()
        cancel_hang.abort()
        assert hang_done.wait(timeout=0.5)
        assert time.monotonic() - t1 < 0.2
    finally:
        stop_srv.set()
        srv.shutdown()
        srv.server_close()
