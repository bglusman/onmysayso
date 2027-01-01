"""Tests that ``hello.smoke = true`` connections never consume household timers or notices."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core-py"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_timers_ws as tws  # noqa: E402
from household.timers import TIMER_PENDING  # noqa: E402


async def _send_smoke_hello(sess: tws._WSSession, device_id: str, token: str, *, smoke: bool = True) -> dict[str, Any]:
    await sess.send({
        "type": "hello",
        "protocol": 1,
        "device_id": device_id,
        "token": token,
        "client_kind": "satellite",
        "smoke": smoke,
        "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
    })
    ev = await sess.recv()
    assert isinstance(ev, dict) and ev["type"] == "hello.ok"
    return ev


def _timer_rows(db_path: Path) -> list[tuple[int, str, str, str, int]]:
    con = sqlite3.connect(db_path)
    try:
        return [
            (int(r[0]), str(r[1]), str(r[2]), str(r[3]), int(r[4]))
            for r in con.execute("SELECT id, device_id, owner, label, fired FROM timers ORDER BY id ASC").fetchall()
        ]
    finally:
        con.close()


class _FakeLocalChat:
    """In-process stub for ``AbortableOpenAIToolChat`` (avoids loopback TCP inside the sandbox)."""

    name = "fake-local"

    def __init__(self, script: list[list[tuple[str, Any]]] | None = None) -> None:
        self._script = list(script or [])

    def chat(self, messages: Any, tools: Any = None, **kwargs: Any) -> Any:
        del messages, tools, kwargs
        events = self._script.pop(0) if self._script else [("text", "Okay.")]
        yield from events


def test_smoke_connection_never_consumes_due_timer_or_notice(tmp_path: Path) -> None:
    local = tws._StubTimerLLM()
    ha = tws._StubTimerHA()
    app, cfg = tws._make_endpoint(tmp_path, local, ha, announce={"mode": "ws_only"}, time_scale=0.01)

    async def case() -> None:
        brain = cfg.brain
        assert brain is not None
        brain.timers.start(asyncio.get_running_loop())
        try:
            # Seed an already-due timer and a queued notice for Alice on the real satellite device.
            tid = brain.timers.set_timer("matrix-gw", 1, "pasta", owner="alice", quiet=False)
            brain.timers._clock = lambda: time.time() + 10.0  # type: ignore[assignment]
            brain.timers.tell("matrix-gw", "alice", "SECRET_HOUSEHOLD_NOTICE")
            await asyncio.sleep(0.05)

            # Smoke connection connects and identifies Alice while the real satellite is offline.
            async with tws._WSSession(app) as smoke:
                ok = await _send_smoke_hello(smoke, "matrix-gw", "gw-tok", smoke=True)
                assert "smoke_check" in ok["features"]
                await smoke.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "account"})
                st = await smoke.recv()
                assert isinstance(st, dict) and st["type"] == "speaker.state" and st["state"] == "identified"
                # Give background delivery tasks a chance to run if smoke isolation were broken.
                await asyncio.sleep(0.1)
                assert smoke.from_app.empty(), "smoke connection received an unsolicited household notify"

                # Timer must still be pending and the queued notice must still be waiting.
                rows = _timer_rows(brain.timers.db_path)
                assert [(r[0], r[4]) for r in rows] == [(tid, TIMER_PENDING)]
                assert len(brain.timers._notices) == 1

            # When the REAL satellite connects and identifies Alice, both the timer and notice arrive.
            async with tws._WSSession(app) as real:
                await real.hello("matrix-gw", "gw-tok")
                await real.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "account"})
                got: list[dict[str, Any]] = []
                deadline = time.monotonic() + 3.0
                while len([x for x in got if x["type"] == "notify"]) < 2 and time.monotonic() < deadline:
                    ev = await real.recv(max(0.1, deadline - time.monotonic()))
                    if isinstance(ev, dict):
                        got.append(ev)
                notifies = [x for x in got if x["type"] == "notify"]
                assert any(n["kind"] == "timer" and "pasta" in n["text"].lower() for n in notifies)
                assert any(n["kind"] == "announcement" and "SECRET_HOUSEHOLD_NOTICE" in n["text"] for n in notifies)
        finally:
            await brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_smoke_connection_receives_only_its_own_timer_and_real_satellite_does_not(tmp_path: Path) -> None:
    local = tws._StubTimerLLM()
    ha = tws._StubTimerHA()
    app, cfg = tws._make_endpoint(tmp_path, local, ha, announce={"mode": "ws_only"}, time_scale=0.02)

    async def case() -> None:
        brain = cfg.brain
        assert brain is not None
        # Use an in-process fake LLM so this test does not require loopback TCP.
        brain._local_llm = _FakeLocalChat([
            [("tool_calls", [{"id": "call-1", "name": "set_timer", "args": {"seconds": 5, "label": "pineapple"}}])],
            [("text", "Timer set for pineapple.")],
        ])
        brain.timers.start(asyncio.get_running_loop())
        try:
            async with tws._WSSession(app) as real, tws._WSSession(app) as smoke:
                await real.hello("matrix-gw", "gw-tok")
                await real.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "account"})
                st_r = await real.recv()
                assert isinstance(st_r, dict) and st_r["state"] == "identified"

                await _send_smoke_hello(smoke, "matrix-gw", "gw-tok", smoke=True)
                await smoke.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "account"})
                st_s = await smoke.recv()
                assert isinstance(st_s, dict) and st_s["state"] == "identified"

                # Smoke connection asks for a timer as Alice.
                await smoke.send({
                    "type": "turn.start",
                    "turn_id": "t-smoke",
                    "input": "text",
                    "text": "set a 5 second timer for pineapple",
                    "speaker": {"account": "@alice:example.org"},
                })
                ev_list = await smoke.until("notify", wait_s=4.0)
                notifies = [e for e in ev_list if isinstance(e, dict) and e["type"] == "notify"]
                assert notifies and notifies[-1]["kind"] == "timer"
                assert "pineapple" in notifies[-1]["text"].lower()

                # Real satellite must NOT receive the smoke connection's timer.
                await asyncio.sleep(0.1)
                assert real.from_app.empty(), "real satellite received a smoke connection timer"
                # Smoke timer owner must be session-scoped (~unknown:...), never 'alice'.
                rows = _timer_rows(brain.timers.db_path)
                assert rows and all(r[2].startswith("~unknown:") for r in rows)
        finally:
            await brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_smoke_connection_does_not_bypass_ha_backoff_in_ws_then_ha(tmp_path: Path) -> None:
    local = tws._StubTimerLLM()
    ha = tws._StubTimerHA()
    app, cfg = tws._make_endpoint(tmp_path, local, ha, announce={"mode": "ws_then_ha"}, time_scale=0.01)

    async def case() -> None:
        brain = cfg.brain
        assert brain is not None
        brain._local_llm = _FakeLocalChat([[("text", "Hello.")]])
        ha_announcements: list[str] = []
        brain.timers._announcer = lambda text: (ha_announcements.append(text), True)[1]
        brain.timers.start(asyncio.get_running_loop())
        try:
            tid = brain.timers.set_timer("matrix-gw", 1, "tea", owner="alice", quiet=False)
            brain.timers._next_try[tid] = time.time() + 300.0
            brain.timers._clock = lambda: time.time() + 10.0  # type: ignore[assignment]
            async with tws._WSSession(app) as smoke:
                await _send_smoke_hello(smoke, "matrix-gw", "gw-tok", smoke=True)
                await smoke.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "account"})
                await smoke.recv()
                # Also finish a turn so on_turn_done runs.
                await smoke.send({
                    "type": "turn.start",
                    "turn_id": "t-1",
                    "input": "text",
                    "text": "hello",
                    "speaker": {"account": "@alice:example.org"},
                })
                done = await smoke.until("reply.done", wait_s=3.0)
                assert any(isinstance(e, dict) and e.get("type") == "reply.done" and e.get("reason") == "complete" for e in done)
                await asyncio.sleep(0.1)
                assert ha_announcements == [], f"smoke connection bypassed HA backoff: {ha_announcements}"
                assert ha.service_calls() == []
                assert [(r[0], r[4]) for r in _timer_rows(brain.timers.db_path)] == [(tid, TIMER_PENDING)]
        finally:
            await brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_smoke_false_on_non_gateway_still_advertises_no_features(tmp_path: Path) -> None:
    local = tws._StubTimerLLM()
    ha = tws._StubTimerHA()
    app, cfg = _make_endpoint_plain(tmp_path, local, ha)

    async def case() -> None:
        assert cfg.brain is not None
        try:
            async with tws._WSSession(app) as plain:
                await plain.send({
                    "type": "hello",
                    "protocol": 1,
                    "device_id": "hh-alice",
                    "token": "alice-tok",
                    "client_kind": "web",
                    "smoke": False,
                })
                ok = await plain.recv()
                assert isinstance(ok, dict) and ok["type"] == "hello.ok"
                assert "features" not in ok
                _ = json.dumps(ok)
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def _make_endpoint_plain(tmp_path: Path, local: Any, ha: Any) -> tuple[Any, Any]:
    return tws._make_endpoint(tmp_path, local, ha)


class _DummyConn:
    def __init__(self, *, busy: bool = False, fail_send: bool = False) -> None:
        self.busy = busy
        self.fail_send = fail_send
        self.sent: list[Any] = []

    async def send_msg(self, msg: Any) -> None:
        if self.fail_send:
            raise ConnectionError("boom")
        self.sent.append(msg)


def _make_userless_endpoint(tmp_path: Path, llm: Any, ha: Any, *, time_scale: float = 0.02) -> tuple[Any, Any]:
    from household.brain import build_household_config
    from household.config import parse_config
    from web_client.server import Config, create_app

    raw = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 5.0,
        "time_scale": time_scale,
        "devices": [
            {
                "device_id": "kitchen-panel",
                "token_sha256": tws._sha("panel-tok"),
                "user": None,
                "ceiling": "household",
                "gateway": False,
            }
        ],
        "llm": {"url": llm.url, "model": "stub-local"},
        "ha": {"url": ha.url, "token": "stub-ha-tok", "dry_run": False},
        "announce": {"mode": "ws_only"},
    }
    hh_cfg = parse_config(raw)
    cfg = build_household_config(hh_cfg, host="127.0.0.1", port=8765)
    assert isinstance(cfg, Config)
    return create_app(cfg), cfg


def test_smoke_never_stores_memory_or_touches_room_game(tmp_path: Path, monkeypatch: Any) -> None:
    from household import brain as brain_mod

    local = tws._StubTimerLLM()
    ha = tws._StubTimerHA()
    app, cfg = tws._make_endpoint(tmp_path, local, ha, announce={"mode": "ws_only"}, time_scale=0.02)

    async def case() -> None:
        brain = cfg.brain
        assert brain is not None
        brain._local_llm = _FakeLocalChat([
            [("text", "Okay.")],
            [("text", "Okay.")],
            [("text", "Okay.")],
        ])
        brain.timers.start(asyncio.get_running_loop())
        seen_room_questions: list[Any] = []
        orig_rq = brain_mod.RoomQuestions

        def spy_rq(*args: Any, **kwargs: Any) -> Any:
            obj = orig_rq(*args, **kwargs)
            seen_room_questions.append(obj)
            return obj

        monkeypatch.setattr(brain_mod, "RoomQuestions", spy_rq)
        aside_calls: list[tuple[str, str]] = []
        orig_aside = brain.questions.aside

        def spy_aside(key: tuple[str, str]) -> None:
            aside_calls.append(key)
            orig_aside(key)

        monkeypatch.setattr(brain.questions, "aside", spy_aside)

        memory_writes: list[Any] = []
        orig_append = brain_mod.TurnMemoryView.append

        def spy_append(self: Any, event: Any) -> None:
            memory_writes.append(event)
            orig_append(self, event)

        monkeypatch.setattr(brain_mod.TurnMemoryView, "append", spy_append)
        try:
            async with tws._WSSession(app) as real, tws._WSSession(app) as smoke:
                await real.send({
                    "type": "hello",
                    "protocol": 1,
                    "device_id": "matrix-gw",
                    "token": "gw-tok",
                    "client_kind": "satellite",
                    "room": "kitchen",
                })
                ok_r = await real.recv()
                assert isinstance(ok_r, dict) and ok_r["type"] == "hello.ok"
                await real.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "account"})
                await real.recv()

                # Start a game on the real satellite and pause it.
                key = ("matrix-gw", "kitchen")
                brain.questions.control(key, "@alice:example.org", "start", solo=True, direct=True)
                brain.questions.steer(key, "@alice:example.org", "pause", named=True)
                game = brain.questions._games[key]
                assert game.paused and not game.aside

                await smoke.send({
                    "type": "hello",
                    "protocol": 1,
                    "device_id": "matrix-gw",
                    "token": "gw-tok",
                    "client_kind": "satellite",
                    "room": "kitchen",
                    "smoke": True,
                })
                ok_s = await smoke.recv()
                assert isinstance(ok_s, dict) and ok_s["type"] == "hello.ok"
                await smoke.send({"type": "speaker.identify", "account": "@alice:example.org", "method": "account"})
                await smoke.recv()

                await smoke.send({
                    "type": "turn.start",
                    "turn_id": "t-smoke-1",
                    "input": "text",
                    "text": "what room am I in?",
                    "speaker": {"account": "@alice:example.org"},
                })
                done = await smoke.until("reply.done", wait_s=3.0)
                assert any(isinstance(e, dict) and e.get("type") == "reply.done" and e.get("reason") == "complete" for e in done)

                # Smoke connection must never write to memory, mark history storable, pass RoomQuestions,
                # call questions.aside, or populate state.game_accounts.
                assert memory_writes == [], f"smoke turn wrote to memory: {memory_writes}"
                smoke_states = [st for st in brain._sessions.values() if st.smoke]
                assert len(smoke_states) == 1
                smoke_state = smoke_states[0]
                assert smoke_state.game_accounts == set()
                turns = [t for past in smoke_state.histories.values() for t in past._turns]
                assert turns and all(not t.storable for t in turns)
                assert seen_room_questions == []
                assert aside_calls == []
                assert not game.aside

            # Closing the smoke connection must NOT have ended the real satellite's game.
            assert brain.questions.exists(("matrix-gw", "kitchen"))
        finally:
            await brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_smoke_timer_never_uses_ha_in_ha_only_or_ws_then_ha(tmp_path: Path) -> None:
    from household.config import AnnounceMode
    from household.timers import PersistentTimerScheduler

    async def case() -> None:
        now = 1000.0
        ha_only_calls: list[str] = []
        sched_ha = PersistentTimerScheduler(
            tmp_path / "ha_only.sqlite",
            clock=lambda: now,
            mode=AnnounceMode.HA_ONLY,
            announcer=lambda text: (ha_only_calls.append(text), True)[1], may_say_hosted=lambda: False
        )
        try:
            smoke_conn = _DummyConn()
            await sched_ha.register_connection("dev", smoke_conn, owner=lambda: "~unknown:s-smoke", smoke=True)
            tid = sched_ha.set_timer("dev", 1, "pineapple", owner="~unknown:s-smoke")
            now = 1005.0
            await sched_ha.deliver_due("dev")
            await sched_ha.deliver_due("dev", owner="~unknown:s-smoke")
            await sched_ha._try_fire(tid)
            assert ha_only_calls == []
            assert smoke_conn.sent == []
            assert [(r[0], r[4]) for r in _timer_rows(sched_ha.db_path)] == [(tid, TIMER_PENDING)]
        finally:
            await sched_ha.shutdown()

        now = 2000.0
        wtha_calls: list[str] = []
        sched_wtha = PersistentTimerScheduler(
            tmp_path / "ws_then_ha.sqlite",
            clock=lambda: now,
            mode=AnnounceMode.WS_THEN_HA,
            announcer=lambda text: (wtha_calls.append(text), True)[1], may_say_hosted=lambda: False
        )
        try:
            # Busy smoke conn: never falls back to HA.
            busy_smoke = _DummyConn(busy=True)
            await sched_wtha.register_connection("dev", busy_smoke, owner=lambda: "~unknown:s-busy", smoke=True)
            tid_busy = sched_wtha.set_timer("dev", 1, "pineapple", owner="~unknown:s-busy")
            now = 2005.0
            await sched_wtha.deliver_due("dev")
            await sched_wtha.deliver_due("dev", owner="~unknown:s-busy")
            await sched_wtha._try_fire(tid_busy)
            assert wtha_calls == []
            assert busy_smoke.sent == []
            assert [(r[0], r[4]) for r in _timer_rows(sched_wtha.db_path) if r[0] == tid_busy] == [(tid_busy, TIMER_PENDING)]

            # Failing WS send on smoke conn: unregisters the conn during delivery, still never falls back to HA (even on retry).
            failing_smoke = _DummyConn(busy=False, fail_send=True)
            await sched_wtha.register_connection("dev", failing_smoke, owner=lambda: "~unknown:s-fail", smoke=True)
            tid_fail = sched_wtha.set_timer("dev", 1, "pineapple", owner="~unknown:s-fail")
            now = 2010.0
            await sched_wtha._try_fire(tid_fail)
            assert wtha_calls == []
            assert "~unknown:s-fail" in sched_wtha._smoke_owners
            now = 3000.0
            await sched_wtha._try_fire(tid_fail)
            assert wtha_calls == []

            # Connected idle smoke conn under ws_then_ha: delivers over WS and does not call HA.
            idle_smoke = _DummyConn(busy=False)
            await sched_wtha.register_connection("dev", idle_smoke, owner=lambda: "~unknown:s-idle", smoke=True)
            tid_ok = sched_wtha.set_timer("dev", 1, "pineapple", owner="~unknown:s-idle")
            now = 3005.0
            await sched_wtha._try_fire(tid_ok)
            assert wtha_calls == []
            assert len(idle_smoke.sent) == 1 and "pineapple" in idle_smoke.sent[0].text.lower()
        finally:
            await sched_wtha.shutdown()

    asyncio.run(case())


def test_hello_ok_advertises_announce_ha_only_only_in_ha_only_mode(tmp_path: Path) -> None:
    local = tws._StubTimerLLM()
    ha = tws._StubTimerHA()
    app_ha, cfg_ha = tws._make_endpoint(
        tmp_path / "ha", local, ha, announce={"mode": "ha_only"}, ha_dry_run=True
    )
    app_wtha, cfg_wtha = tws._make_endpoint(
        tmp_path / "wtha", local, ha, announce={"mode": "ws_then_ha"}, ha_dry_run=True
    )

    async def case() -> None:
        assert cfg_ha.brain is not None and cfg_wtha.brain is not None
        try:
            async with tws._WSSession(app_ha) as s_ha:
                ok_ha = await _send_smoke_hello(s_ha, "matrix-gw", "gw-tok", smoke=True)
                assert "announce_ha_only" in ok_ha["features"]
            async with tws._WSSession(app_wtha) as s_wtha:
                ok_wtha = await _send_smoke_hello(s_wtha, "matrix-gw", "gw-tok", smoke=True)
                assert "announce_ha_only" not in ok_wtha["features"]
        finally:
            await cfg_ha.brain.shutdown()
            await cfg_wtha.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()


def test_smoke_register_connection_does_not_schedule_due_household_timer(tmp_path: Path) -> None:
    from household.config import AnnounceMode
    from household.timers import PersistentTimerScheduler

    async def case() -> None:
        now = 1000.0
        ha_calls: list[str] = []
        sched = PersistentTimerScheduler(
            tmp_path / "reg.sqlite",
            clock=lambda: now,
            mode=AnnounceMode.WS_THEN_HA,
            announcer=lambda text: (ha_calls.append(text), True)[1], may_say_hosted=lambda: False
        )
        try:
            tid = sched.set_timer("dev", 1, "pasta", owner="alice")
            now = 1005.0
            smoke_conn = _DummyConn(busy=False)
            await sched.register_connection("dev", smoke_conn, owner=lambda: "~unknown:s-smoke", smoke=True)
            await asyncio.sleep(0.05)
            assert ha_calls == [], f"smoke register_connection scheduled household delivery: {ha_calls}"
            assert smoke_conn.sent == []
            assert [(r[0], r[4]) for r in _timer_rows(sched.db_path)] == [(tid, TIMER_PENDING)]
        finally:
            await sched.shutdown()

    asyncio.run(case())


def test_smoke_idle_targets_with_owner_none_never_bypasses_backed_off_timer(tmp_path: Path) -> None:
    from household.config import AnnounceMode
    from household.timers import PersistentTimerScheduler

    async def case() -> None:
        now = 1000.0
        ha_calls: list[str] = []
        sched = PersistentTimerScheduler(
            tmp_path / "idle.sqlite",
            clock=lambda: now,
            mode=AnnounceMode.WS_THEN_HA,
            announcer=lambda text: (ha_calls.append(text), True)[1], may_say_hosted=lambda: False
        )
        try:
            tid = sched.set_timer("dev", 1, "tea", owner="alice")
            now = 1005.0
            sched._next_try[tid] = now + 300.0
            smoke_conn = _DummyConn(busy=False)
            await sched.register_connection("dev", smoke_conn, owner=lambda: "~unknown:s-smoke", smoke=True)
            assert sched._idle_targets("dev", None) == []
            await sched.deliver_due("dev")
            assert ha_calls == [], f"smoke connection in _idle_targets(None) bypassed backoff: {ha_calls}"
            assert smoke_conn.sent == []
            assert [(r[0], r[4]) for r in _timer_rows(sched.db_path)] == [(tid, TIMER_PENDING)]
        finally:
            await sched.shutdown()

    asyncio.run(case())


def test_smoke_set_waiting_on_tool_does_not_schedule_household_delivery(tmp_path: Path) -> None:
    from household.config import AnnounceMode
    from household.timers import PersistentTimerScheduler

    async def case() -> None:
        now = 1000.0
        ha_calls: list[str] = []
        sched = PersistentTimerScheduler(
            tmp_path / "tool_wait.sqlite",
            clock=lambda: now,
            mode=AnnounceMode.WS_THEN_HA,
            announcer=lambda text: (ha_calls.append(text), True)[1], may_say_hosted=lambda: False
        )
        try:
            tid = sched.set_timer("dev", 1, "soup", owner="alice")
            now = 1005.0
            smoke_conn = _DummyConn(busy=True)
            await sched.register_connection("dev", smoke_conn, owner=lambda: "~unknown:s-smoke", smoke=True)
            sched.set_waiting_on_tool("dev", smoke_conn, waiting=True)
            await asyncio.sleep(0.05)
            assert ha_calls == [], f"smoke tool-wait path scheduled household delivery: {ha_calls}"
            assert smoke_conn.sent == []
            assert [(r[0], r[4]) for r in _timer_rows(sched.db_path)] == [(tid, TIMER_PENDING)]
        finally:
            await sched.shutdown()

    asyncio.run(case())


def test_smoke_on_non_gateway_userless_device_is_session_isolated(tmp_path: Path) -> None:
    from household.timers import DEVICE_OWNER

    local = tws._StubTimerLLM()
    ha = tws._StubTimerHA()
    app, cfg = _make_userless_endpoint(tmp_path, local, ha, time_scale=0.02)

    async def case() -> None:
        brain = cfg.brain
        assert brain is not None
        brain._local_llm = _FakeLocalChat([
            [("tool_calls", [{"id": "call-1", "name": "set_timer", "args": {"seconds": 5, "label": "pineapple"}}])],
            [("text", "Timer set for pineapple.")],
        ])
        brain.timers.start(asyncio.get_running_loop())
        try:
            # Seed a due household DEVICE_OWNER timer before the smoke connection connects.
            hh_tid = brain.timers.set_timer("kitchen-panel", 1, "pasta", owner=DEVICE_OWNER, quiet=False)
            brain.timers._clock = lambda: time.time() + 10.0  # type: ignore[assignment]
            await asyncio.sleep(0.05)

            async with tws._WSSession(app) as smoke:
                await _send_smoke_hello(smoke, "kitchen-panel", "panel-tok", smoke=True)
                await asyncio.sleep(0.1)
                assert smoke.from_app.empty(), "smoke non-gateway userless connection received household timer"
                assert [(r[0], r[4]) for r in _timer_rows(brain.timers.db_path)] == [(hh_tid, TIMER_PENDING)]
                smoke_states = [st for st in brain._sessions.values() if st.smoke]
                assert len(smoke_states) == 1
                assert smoke_states[0].delivery_owner.startswith("~unknown:")
                assert brain.timers._idle_targets("kitchen-panel", DEVICE_OWNER) == []

                async with tws._WSSession(app) as real:
                    await real.hello("kitchen-panel", "panel-tok")
                    real_ev = await real.until("notify", wait_s=3.0)
                    real_notifies = [e for e in real_ev if isinstance(e, dict) and e["type"] == "notify"]
                    assert any(n["kind"] == "timer" and "pasta" in n["text"].lower() for n in real_notifies)

                    # Smoke connection sets a timer: it must be owned by its own session, not DEVICE_OWNER.
                    await smoke.send({
                        "type": "turn.start",
                        "turn_id": "t-smoke-u",
                        "input": "text",
                        "text": "set a 5 second timer for pineapple",
                    })
                    smoke_ev = await smoke.until("notify", wait_s=4.0)
                    smoke_notifies = [e for e in smoke_ev if isinstance(e, dict) and e["type"] == "notify"]
                    assert smoke_notifies and smoke_notifies[-1]["kind"] == "timer"
                    assert smoke_notifies[-1]["duration_s"] == 5

                    await asyncio.sleep(0.1)
                    assert real.from_app.empty(), "real non-gateway userless device heard smoke timer"
                    rows = _timer_rows(brain.timers.db_path)
                    smoke_rows = [r for r in rows if r[0] != hh_tid]
                    assert smoke_rows and all(r[2].startswith("~unknown:") and r[2] != DEVICE_OWNER for r in smoke_rows)
        finally:
            await brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        local.stop()
        ha.stop()
