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
from onmysayso_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from onmysayso_programs.schema import PROGRAM_TOOL
from onmysayso_protocol import messages as m
from onmysayso_tools.home import HOME_TOOL
from onmysayso_tools.tools import BY_NAME, ToolContext
from onmysayso_voice.speakerid.access import PROFILES, Cap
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
from household.config import DeviceRecord, load_config, normalize_llm_base  # noqa: E402
from household.policy import TurnDecision, decide_turn  # noqa: E402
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
        "llm": {"url": "http://127.0.0.1:18080/v1", "model": "stub-local"},
        "hosted": {"url": "http://127.0.0.1:18081/v1", "model": "stub-hosted", "prefer": True},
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
    assert _sha("alice-tok") not in repr(cfg)
    assert "ha-tok" not in repr(cfg)


def test_tool_cap_table_matches_librarian_tools_and_unknown_fails_closed() -> None:
    assert set(TOOL_CAP) == set(BY_NAME) | {HOME_TOOL, PROGRAM_TOOL, "questions_game", "set_listening_mode", "media", "recipe"}
    assert cap_for_tool("definitely_not_a_tool") == Cap.LOCKS


def test_authority_ceilings_and_call_time_dispatch_enforcement(tmp_path: Path) -> None:
    child_access = access_for_turn(ceiling="child", user="Sam", guest_hint=False)
    assert child_access.profile == ProfileName.CHILD.value
    assert not child_access.allows(Cap.HOSTED_MODELS)
    assert not child_access.allows(Cap.DEVICE_CONTROL)
    assert not child_access.allows(Cap.MEMORY_READ)
    assert not child_access.allows(Cap.MEMORY_WRITE)
    assert not child_access.allows(Cap.WEB_EGRESS)

    child_names = {t.name for t in offered_tools(decision=TurnDecision(access=child_access, mode="normal", person="Sam"))}
    assert "set_timer" in child_names
    assert not (child_names & {"office_light", "ha_state", "remember", "memory_search", "forget", "web_search", "fetch_url"})

    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    try:
        ctx = ToolContext(None, mem, "Sam", "s1", child=True)
        for forbidden in ("office_light", "remember", "memory_search", "web_search", "fetch_url"):
            out = dispatch_tool(forbidden, {"on": True, "fact": "x", "query": "x", "url": "https://example.com"}, ctx, decision=TurnDecision(access=child_access, mode="normal", person="Sam"))
            assert out.startswith("refused:"), (forbidden, out)
    finally:
        mem.close()

    unknown_access = access_for_turn(ceiling="superadmin", user="Mallory", guest_hint=False)
    assert unknown_access.profile == "unknown" and unknown_access.caps == PROFILES["unknown"]

    guest_hint = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=True)
    assert guest_hint.access.profile == "guest" and guest_hint.person is None and guest_hint.guest
    assert not may_use_hosted(decision=guest_hint, prefer_hosted=True)

    def hosted(ceiling: str, mode: str, prefer: bool = True) -> bool:
        return may_use_hosted(decision=decide_turn(ceiling=ceiling, user="Alice", mode=mode, guest_hint=False), prefer_hosted=prefer)

    assert hosted("adult", "normal") is True
    assert hosted("adult", "private") is True  # "just for me": the household, not the companies
    assert hosted("adult", "off_the_record") is True  # about saving
    assert hosted("adult", "normal", prefer=False) is False
    assert hosted("child", "normal") is False


@pytest.mark.parametrize("ceiling", ["adult", "teen", "household", "guest", "child", "unknown", "superadmin"])
@pytest.mark.parametrize("user", ["Alice", None])
@pytest.mark.parametrize("hint", [False, True])
@pytest.mark.parametrize("mode", ["normal", "private", "off_the_record"])
def test_decision_properties_match_the_old_server_derivation(ceiling: str, user: str | None, hint: bool, mode: str) -> None:
    """Shared, unknown and unnamed devices cannot acquire a personal identity."""
    if ceiling == "superadmin" or (ceiling in ("household", "guest") and user is not None) or (
        ceiling == "adult" and user is None
    ):
        with pytest.raises(ValueError):
            DeviceRecord(device_id="d", token_sha256=bytes(32), user=user, ceiling=ceiling)
    else:
        DeviceRecord(device_id="d", token_sha256=bytes(32), user=user, ceiling=ceiling)
    d = decide_turn(ceiling=ceiling, user=user, mode=mode, guest_hint=hint)
    assert d.guest == (hint or ceiling in ("household", "guest", "unknown", "superadmin") or user is None)
    assert d.child == (ceiling in ("child", "unknown", "superadmin"))
    assert d.private_turn == d.holds_private == (mode != "normal") and d.no_store == (mode == "off_the_record")


def test_decision_logs_text_only_for_a_normal_adult_turn() -> None:
    assert decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False).logs_text is True
    assert decide_turn(ceiling="adult", user="Alice", mode="private", guest_hint=False).logs_text is False
    assert decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=True).logs_text is False
    assert decide_turn(ceiling="adult", user=None, mode="normal", guest_hint=False).logs_text is False
    for c in ("teen", "household", "guest", "child", "unknown"):
        assert decide_turn(ceiling=c, user="Alice", mode="normal", guest_hint=False).logs_text is False


def test_decision_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError):
        TurnDecision(access=access_for_turn(ceiling="adult", user="A", guest_hint=False), mode="loud", person="A")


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

        adult_view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s1", access=adult_access, no_store=False, guest=False)
        adult_view.append(Event(session_id="s1", said_by="Alice", kind="remember", text="garage code 4417", visibility="household"))
        adult_view.flush()

        adult_view2 = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s2", access=adult_access, no_store=False, guest=False)
        assert "4417" in adult_view2.profile(Viewer("Alice", local=False, guest=False))

        child_view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s3", access=child_access, no_store=False, guest=False)
        assert isinstance(child_view, NoMemoryView)
        assert child_view.profile(Viewer("Alice", local=True, guest=False)) == ""
        assert child_view.search("garage", Viewer("Alice", local=True, guest=False)) == []

        otr_view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s4", access=adult_access, no_store=True, guest=False)
        otr_view.append(Event(session_id="s4", said_by="Alice", kind="remember", text="parrot zorblax", visibility="household"))
        otr_view.flush()

        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert b"zorblax" not in path.read_bytes().lower()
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
        adult_view = memory_for_turn(policy, adult_history, unsure_whose=False, session_id="s-adult", access=adult_access, no_store=False, guest=False)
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
        child_view = memory_for_turn(policy, kid_history, unsure_whose=False, session_id="s-kid-1", access=child_access, no_store=False, guest=False)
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
            policy, ConnectionHistory(), unsure_whose=False, session_id="s-kid-2", access=child_access, no_store=False, guest=False
        )
        assert child_view_other_conn.recent(kid_viewer) == []

        # Direct TurnMemoryView with child access also exposes only connection history, never persistent memory.
        direct_child_view = TurnMemoryView(
            policy, kid_history, unsure_whose=False, session_id="s-kid-1", access=child_access, no_store=False, guest=False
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
        guest_view = memory_for_turn(policy, guest_history, unsure_whose=False, session_id="s-guest-1", access=guest_access, no_store=False, guest=True)
        assert isinstance(guest_view, NoMemoryView)
        assert guest_view.profile(guest_viewer) == ""
        assert guest_view.search("garage", guest_viewer, scope="household") == []
        assert [e.text for e in guest_view.recent(guest_viewer)] == ["what time is it in Rome", "It is afternoon in Rome."]
        guest_view_other_conn = memory_for_turn(
            policy, ConnectionHistory(), unsure_whose=False, session_id="s-guest-2", access=guest_access, no_store=False, guest=True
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


class _FakeConn:
    def __init__(self, *, busy: bool = False) -> None:
        self.busy = busy
        self.sent: list[m.ServerMessage] = []

    async def send_msg(self, msg: m.ServerMessage) -> None:
        self.sent.append(msg)


def test_persistent_timers_survive_restart_and_fire_once(tmp_path: Path) -> None:
    db = tmp_path / "timers.sqlite"

    async def case() -> None:
        loop = asyncio.get_running_loop()
        s1 = PersistentTimerScheduler(db, time_scale=0.05, may_say_hosted=lambda: False)
        s1.start(loop)
        alice_timers = DeviceTimers(s1, "hh-alice")
        bob_timers = DeviceTimers(s1, "hh-bob")
        alice_timers.set(2, "tea")  # 0.1 s real time
        bob_timers.set(20, "pasta")
        assert bob_timers.cancel_label("pasta") == 1
        assert bob_timers.remaining() == []
        await s1.shutdown()

        # Wait until Alice's timer is overdue, then restart on the same SQLite file.
        await asyncio.sleep(0.15)
        s2 = PersistentTimerScheduler(db, time_scale=0.05, may_say_hosted=lambda: False)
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


# ------------------------------------------------------------------------------------------- env secrets and via_curl

def _raw_cfg(tmp_path: Path, **over: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [{"device_id": "hh-alice", "token_sha256": _sha("alice-tok"), "user": "Alice", "ceiling": "adult"}],
        "llm": {"url": "http://127.0.0.1:18090/v1", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:18123"},
    }
    raw.update(over)
    return raw


def test_the_page_has_words_for_every_kind_of_model_failure() -> None:
    from household.llm import ErrorCategory
    from web_client.server import WHY_NO_ANSWER

    assert set(WHY_NO_ANSWER) == {str(c) for c in ErrorCategory} - {"unknown"}


def test_a_state_dir_in_the_home_directory_is_one_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from household.config import parse_config

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert parse_config(_raw_cfg(tmp_path, state_dir="~/oms-state")).state_dir == tmp_path / "oms-state"


def test_state_dir_with_existing_unexpanded_folder_refuses_to_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from household.config import parse_config

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "~" / "oms"
    legacy.mkdir(parents=True)
    with pytest.raises(ValueError, match="move it") as ei:
        parse_config(_raw_cfg(tmp_path, state_dir="~/oms"))
    msg = str(ei.value)
    assert str(legacy) in msg and str(tmp_path / "oms") in msg
    (tmp_path / "oms").mkdir()  # memory made it long ago: moving the folder itself would put it inside, where nobody looks
    with pytest.raises(ValueError, match="which also exists: move what is in the first one into it"):
        parse_config(_raw_cfg(tmp_path, state_dir="~/oms"))


def test_state_dir_with_unknown_tilde_user_is_a_value_error_not_a_traceback(tmp_path: Path) -> None:
    import subprocess
    from household.config import parse_config

    with pytest.raises(ValueError, match="state_dir"):
        parse_config(_raw_cfg(tmp_path, state_dir="~nosuchuser/x"))
    cfg_file = tmp_path / "household.json"
    cfg_file.write_text(json.dumps(_raw_cfg(tmp_path, state_dir="~nosuchuser/x")))
    endpoint = Path(__file__).resolve().parents[1] / "endpoint.py"
    res = subprocess.run([sys.executable, str(endpoint), "--config", str(cfg_file), "--check"], capture_output=True, text=True, check=False)
    assert res.returncode == 1 and "PROBLEM" in res.stderr and "Traceback" not in res.stderr


def test_secrets_resolve_from_named_env_vars_and_never_show_in_repr(tmp_path: Path) -> None:
    from household.config import parse_config

    raw = _raw_cfg(
        tmp_path,
        llm={"url": "http://127.0.0.1:18090/v1", "model": "q", "api_key_env": "OMLX_API_KEY"},
        hosted={"url": "http://h.invalid/v1", "model": "h", "api_key_env": "HOSTED_KEY"},
        ha={"url": "http://127.0.0.1:18123", "token_env": "HA_TOKEN", "via_curl": True},
    )
    env = {"OMLX_API_KEY": "k-omlx-123", "HOSTED_KEY": "k-host-456", "HA_TOKEN": "t-ha-789"}
    cfg = parse_config(raw, environ=env)
    assert cfg.llm.api_key == "k-omlx-123" and cfg.hosted is not None and cfg.hosted.api_key == "k-host-456"
    assert cfg.ha.token == "t-ha-789" and cfg.ha.via_curl is True
    assert not any(v in repr(cfg) for v in env.values())


@pytest.mark.parametrize("value", [None, ""])
def test_a_named_env_var_that_is_unset_or_empty_fails_startup_without_leaking(tmp_path: Path, value: str | None) -> None:
    from household.config import parse_config

    raw = _raw_cfg(tmp_path, llm={"url": "http://x/v1", "model": "q", "api_key_env": "OMLX_API_KEY"})
    env = {} if value is None else {"OMLX_API_KEY": value, "OTHER": "do-not-leak"}
    with pytest.raises(ValueError, match="OMLX_API_KEY") as ei:
        parse_config(raw, environ=env)
    assert "do-not-leak" not in str(ei.value)


def test_literal_and_env_secret_together_is_an_error_and_literals_still_work(tmp_path: Path) -> None:
    from household.config import parse_config

    both = _raw_cfg(tmp_path, ha={"url": "http://x", "token": "lit", "token_env": "HA_TOKEN"})
    with pytest.raises(ValueError, match="not both"):
        parse_config(both, environ={"HA_TOKEN": "t"})
    lit = parse_config(_raw_cfg(tmp_path, ha={"url": "http://x", "token": "lit"}), environ={})
    assert lit.ha.token == "lit" and lit.ha.via_curl is False
    with pytest.raises(ValueError, match="via_curl"):
        parse_config(_raw_cfg(tmp_path, ha={"url": "http://x", "via_curl": "yes"}), environ={})


def test_via_curl_reaches_the_brains_ha_client_and_the_request_goes_through_curl(tmp_path: Path) -> None:
    """The HaClient the brain builds uses /usr/bin/curl when configured; the fake HA sees curl's user agent."""
    from household.brain import HouseholdBrain
    from household.config import parse_config

    seen: dict[str, str] = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen["ua"] = self.headers.get("User-Agent", "")
            seen["auth"] = "ok" if self.headers.get("Authorization") == "Bearer t-ha-789" else "bad"
            body = b'{"state": "on"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: object) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        raw = _raw_cfg(tmp_path, ha={"url": f"http://127.0.0.1:{srv.server_address[1]}", "token_env": "HA_TOKEN", "via_curl": True})
        brain = HouseholdBrain(parse_config(raw, environ={"HA_TOKEN": "t-ha-789"}))
        assert brain._ha.via_curl is True
        assert brain._ha.state("light.office_lamp") == {"state": "on"}
        assert seen["ua"].startswith("curl/") and seen["auth"] == "ok"
        asyncio.run(brain.shutdown())
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize(("status", "expected"), [
    (307, "redirect"),
    (400, "bad_request"),
    (401, "auth"),
    (402, "quota"),
    (403, "auth"),
    (404, "bad_request"),
    (408, "timeout"),
    (418, "unknown"),
    (422, "bad_request"),
    (429, "rate_limited"),
    (500, "server"),
    (503, "server"),
])
def test_brain_error_category_for_http_status(monkeypatch: pytest.MonkeyPatch, status: int, expected: str) -> None:
    from household.llm import ErrorCategory

    class _FakeResp:
        def __init__(self) -> None:
            self.status = status

        def read(self, n: int = -1) -> bytes:
            return b""

        def close(self) -> None:
            pass

    class _FakeConn:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.sock = None

        def connect(self) -> None:
            pass

        def request(self, *args: Any, **kwargs: Any) -> None:
            pass

        def getresponse(self) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeConn)
    client = AbortableOpenAIToolChat("stub", "http://127.0.0.1:9/v1", timeout=5.0)
    with pytest.raises(BrainError) as ei:
        list(client.chat([{"role": "user", "content": "hi"}], []))
    assert str(ei.value) == f"local:stub: HTTP {status}"
    assert ei.value.category == ErrorCategory(expected)


@pytest.mark.parametrize(("status", "ctype", "body", "expected"), [
    (429, "application/json", b'{"error":{"code":"insufficient_quota","message":"quota exceeded"}}', "quota"),
    (429, "application/json", b'{"error":{"code":"rate_limit_exceeded","message":"slow down"}}', "rate_limited"),
    (403, "application/json", b'{"error":{"code":"unsupported_country_region_territory","message":"region not supported"}}', "region"),
    (200, "application/json", b'{"error":{"code":"insufficient_quota","message":"no credit"}}', "quota"),
    (200, "application/json", b'{"error":{"message":"internal failure"}}', "server"),
    (200, "text/event-stream", b'data: {"error":{"message":"stream broke"}}\n\n', "server"),
])
def test_brain_error_category_for_error_bodies(
    monkeypatch: pytest.MonkeyPatch, status: int, ctype: str, body: bytes, expected: str
) -> None:
    from household.llm import ErrorCategory

    class _FakeResp:
        def __init__(self) -> None:
            self.status = status
            self._lines = body.splitlines(keepends=True)

        def getheader(self, name: str) -> str:
            return ctype if name.lower() == "content-type" else ""

        def read(self, n: int = -1) -> bytes:
            return body

        def readline(self) -> bytes:
            return self._lines.pop(0) if self._lines else b""

        def close(self) -> None:
            pass

    class _FakeConn:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.sock = None

        def connect(self) -> None:
            pass

        def request(self, *args: Any, **kwargs: Any) -> None:
            pass

        def getresponse(self) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeConn)
    client = AbortableOpenAIToolChat("stub", "http://127.0.0.1:9/v1", timeout=5.0)
    with pytest.raises(BrainError) as ei:
        list(client.chat([{"role": "user", "content": "hi"}], []))
    assert ei.value.category == ErrorCategory(expected)


@pytest.mark.parametrize(("exc", "expected"), [
    (TimeoutError("boom"), "timeout"),
    (ConnectionRefusedError("refused"), "network"),
    (OSError("unreachable"), "network"),
    (http.client.RemoteDisconnected("closed"), "network"),
    (ValueError("bad value"), "unknown"),
])
def test_brain_error_category_for_exception(monkeypatch: pytest.MonkeyPatch, exc: Exception, expected: str) -> None:
    from household.llm import ErrorCategory

    def fail_connect(self: Any) -> None:
        raise exc

    monkeypatch.setattr(http.client.HTTPConnection, "connect", fail_connect)
    client = AbortableOpenAIToolChat("stub", "http://127.0.0.1:9/v1", timeout=1.0)
    with pytest.raises(BrainError) as ei:
        list(client.chat([{"role": "user", "content": "hi"}], []))
    assert str(ei.value) == f"local:stub: {type(exc).__name__}"
    assert ei.value.category == ErrorCategory(expected)
    assert ei.value.__cause__ is exc


def test_brain_error_category_for_too_slow_to_choose(monkeypatch: pytest.MonkeyPatch) -> None:
    from household.llm import ErrorCategory

    class _FakeResp:
        status = 200

        def getheader(self, name: str) -> str:
            return "text/event-stream"

        def readline(self) -> bytes:
            time.sleep(0.05)
            return b": keepalive\n"

        def close(self) -> None:
            pass

    class _FakeConn:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.sock = None

        def connect(self) -> None:
            pass

        def request(self, *args: Any, **kwargs: Any) -> None:
            pass

        def getresponse(self) -> _FakeResp:
            return _FakeResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", _FakeConn)
    client = AbortableOpenAIToolChat("stub", "http://127.0.0.1:9/v1", timeout=5.0)
    tool = {"type": "function", "function": {"name": "noop", "parameters": {"type": "object", "properties": {}}}}
    with pytest.raises(BrainError, match="too slow to choose") as ei:
        list(client.chat([{"role": "user", "content": "hi"}], [tool], must_call_within=0.02))
    assert ei.value.category == ErrorCategory.TIMEOUT
