"""Unit tests: timer owners, quiet redaction, private/OTR refusal, migration, retry/backoff, delivery modes."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_memory.memory import LogMemory, MemoryPolicy
from onmysayso_memory.people import PersonId
from onmysayso_protocol import messages as m
from onmysayso_tools.announce import AnnounceConfig, Announcer
from onmysayso_tools.ha import HaClient, HaError
from onmysayso_tools.tools import ToolContext

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import (  # noqa: E402
    REFUSED_PRIVATE_TIMER,
    TIMER_TOOLS,
    dispatch_tool,
    offered_tools,
)
from household.brain import HouseholdBrain  # noqa: E402
from household.config import AnnounceMode, CoreAnnounceConfig, parse_config  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.timers import (  # noqa: E402
    DEVICE_OWNER,
    TIMER_FIRED,
    ENTRY_GAVE_UP,
    TIMER_PENDING,
    UNKNOWN_OWNER,
    DeviceTimers,
    PersistentTimerScheduler,
    default_backoff_s,
    timer_scope,
)


def _sha(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _raw_cfg(tmp_path: Path, **over: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [
            {"device_id": "hh-alice", "token_sha256": _sha("alice-tok"), "user": "Alice", "ceiling": "adult"},
        ],
        "llm": {"url": "http://127.0.0.1:18090/v1", "model": "stub-local"},
        "ha": {"url": "http://127.0.0.1:18123", "token": "ha-tok", "dry_run": False},
    }
    raw.update(over)
    return raw


class _FakeConn:
    def __init__(self, *, busy: bool = False, fail: bool = False) -> None:
        self.busy = busy
        self.fail = fail
        self.sent: list[m.ServerMessage] = []

    async def send_msg(self, msg: m.ServerMessage) -> None:
        if self.fail:
            raise ConnectionError("socket closed")
        self.sent.append(msg)


class _FakeHA(HaClient):
    def __init__(self, *, states: dict[str, dict[str, Any]] | None = None, dry_run: bool = False) -> None:
        super().__init__(token="t-test", url="http://ha.invalid", dry_run=dry_run)
        self.states: dict[str, dict[str, Any]] = dict(states or {})
        self.sent: list[tuple[str, str, dict[str, Any] | None]] = []

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if method == "GET":
            entity_id = path.rsplit("/", 1)[1]
            if entity_id not in self.states:
                raise HaError("404")
            return self.states[entity_id]
        self.sent.append((method, path, body))
        return []


class _FakeAssistant:
    def __init__(self, timers: DeviceTimers) -> None:
        self.timers = timers


def _assert_absent(root: Path, *needles: bytes) -> None:
    """No file under ``root`` contains any of ``needles`` (sync helper: pathlib reads stay out of async tests)."""
    for path in root.rglob("*"):
        if path.is_file():
            blob = path.read_bytes()
            for needle in needles:
                assert needle not in blob


class _Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# ------------------------------------------------------------------ config parsing


def test_announce_config_absent_defaults_to_none_and_present_parses_all_fields(tmp_path: Path) -> None:
    cfg_none = parse_config(_raw_cfg(tmp_path))
    assert cfg_none.announce is None

    cfg = parse_config(_raw_cfg(
        tmp_path,
        announce={
            "notify": "notify.mobile_app_fake",
            "tts_engine": "tts.fake",
            "media_player": "media_player.fake",
            "when_busy": "notify_only",
            "media_interrupt": "pause_resume",
            "late_after_s": 45,
        },
    ))
    assert cfg.announce == CoreAnnounceConfig(
        mode=AnnounceMode.WS_THEN_HA,
        targets=AnnounceConfig(
            notify="notify.mobile_app_fake",
            tts_engine="tts.fake",
            media_player="media_player.fake",
            when_busy="notify_only",
            media_interrupt="pause_resume",
        ),
        late_after_s=45.0,
    )


def test_announce_config_rejects_both_unknown_mode_unknown_keys_and_missing_token(tmp_path: Path) -> None:
    for bad_mode in ("both", "ha_then_ws", "", 123, True):
        with pytest.raises(ValueError, match="mode"):
            parse_config(_raw_cfg(tmp_path, announce={"mode": bad_mode, "notify": "notify.mobile_app_fake"}))

    with pytest.raises(ValueError, match="unknown announce"):
        parse_config(_raw_cfg(tmp_path, announce={"notify": "notify.mobile_app_fake", "extra_key": 1}))

    with pytest.raises(ValueError, match="late_after_s"):
        parse_config(_raw_cfg(tmp_path, announce={"notify": "notify.mobile_app_fake", "late_after_s": -1}))

    # Missing token with dry_run=False must fail startup for ws_then_ha (default) and ha_only.
    for mode in ("ws_then_ha", "ha_only"):
        with pytest.raises(ValueError, match="token"):
            parse_config(_raw_cfg(
                tmp_path,
                ha={"url": "http://127.0.0.1:18123", "dry_run": False},
                announce={"mode": mode, "notify": "notify.mobile_app_fake"},
            ))

    # token_env satisfies token requirement without leaking secret into repr.
    cfg_env = parse_config(
        _raw_cfg(
            tmp_path,
            ha={"url": "http://127.0.0.1:18123", "token_env": "HA_TOK", "dry_run": False},
            announce={"mode": "ha_only", "notify": "notify.mobile_app_fake"},
        ),
        environ={"HA_TOK": "super-secret-ha-token"},
    )
    assert cfg_env.announce is not None and cfg_env.announce.mode == AnnounceMode.HA_ONLY
    assert "super-secret-ha-token" not in repr(cfg_env)

    # dry_run=True without token is accepted and runs announcer in dry-run (sends nothing, returns True).
    cfg_dry = parse_config(_raw_cfg(
        tmp_path,
        ha={"url": "http://127.0.0.1:1", "dry_run": True},
        announce={"mode": "ha_only", "notify": "notify.mobile_app_fake"},
    ))
    brain = HouseholdBrain(cfg_dry)
    try:
        assert brain.timers.mode == AnnounceMode.HA_ONLY
        assert brain.timers._announcer is not None
        assert brain.timers._announcer("Your tea timer is done.") is True
        assert len(brain._ha.calls) == 1 and brain._ha.calls[0]["dry_run"] is True
    finally:
        asyncio.run(brain.shutdown())


# ------------------------------------------------------------------ migration


def test_migration_adds_columns_to_old_schema_db_without_losing_rows(tmp_path: Path) -> None:
    db = tmp_path / "timers.sqlite"
    with sqlite3.connect(db) as raw:
        raw.executescript("""
            CREATE TABLE timers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                label TEXT NOT NULL,
                duration_s INTEGER NOT NULL,
                due_epoch REAL NOT NULL,
                fired INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO timers(device_id, label, duration_s, due_epoch, fired)
            VALUES ('hh-alice', 'legacy tea', 10, 900.0, 0),
                   ('hh-alice', 'old done', 5, 800.0, 1);
        """)

    clk = _Clock(1000.0)

    async def case() -> None:
        sched = PersistentTimerScheduler(db, clock=clk, mode=AnnounceMode.WS_ONLY, late_after_s=30.0, may_say_hosted=lambda: False)
        try:
            with sqlite3.connect(db) as raw:
                cols = {row[1] for row in raw.execute("PRAGMA table_info(timers)").fetchall()}
                assert {"owner", "quiet", "attempts"} <= cols
                rows = raw.execute(
                    "SELECT device_id, owner, label, quiet, attempts, fired FROM timers ORDER BY id"
                ).fetchall()
                assert rows == [
                    ("hh-alice", "", "legacy tea", 0, 0, 0),
                    ("hh-alice", "", "old done", 0, 0, 1),
                ]

            conn = _FakeConn()
            sched.start(asyncio.get_running_loop())
            await sched.register_connection("hh-alice", conn, owner=lambda: "")
            await sched.deliver_due("hh-alice")
            assert len(conn.sent) == 1
            note = conn.sent[0]
            assert isinstance(note, m.Notify)
            assert note.label == "legacy tea"
            assert note.text == "Your legacy tea timer is done (late)."
        finally:
            await sched.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ owner scoping & timer_scope


def test_timer_scope_derivation_for_all_profiles() -> None:
    adult_dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert timer_scope(decision=adult_dec, roster_person=PersonId("alice_id")) == ("alice_id", False)
    assert timer_scope(decision=adult_dec, roster_person=None) == ("alice", False)

    child_dec = decide_turn(ceiling="child", user="Sam", mode="normal", guest_hint=False)
    assert timer_scope(decision=child_dec, roster_person=PersonId("sam_id")) == ("sam_id", True)
    assert timer_scope(decision=child_dec, roster_person=None) == ("sam", True)

    guest_dec = decide_turn(ceiling="guest", user=None, mode="normal", guest_hint=False)
    assert timer_scope(decision=guest_dec, roster_person=None) == (UNKNOWN_OWNER, True)

    hint_dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=True)
    assert timer_scope(decision=hint_dec, roster_person=None) == (UNKNOWN_OWNER, True)

    unknown_dec = decide_turn(ceiling="unknown", user="Mallory", mode="normal", guest_hint=False)
    assert timer_scope(decision=unknown_dec, roster_person=None) == (UNKNOWN_OWNER, True)


def test_owner_scoping_isolates_alice_bob_and_unknown_on_same_device(tmp_path: Path) -> None:
    clk = _Clock(1000.0)
    sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=clk, may_say_hosted=lambda: False)
    try:
        alice = DeviceTimers(sched, "matrix-gw", owner="alice", quiet=False)
        bob = DeviceTimers(sched, "matrix-gw", owner="bob", quiet=False)
        unk = DeviceTimers(sched, "matrix-gw", owner=UNKNOWN_OWNER, quiet=True)

        alice.set(120, "pasta")
        alice.set(300, "roast")
        bob.set(60, "eggs")
        unk.set(180, "secret")

        assert [lab for lab, _ in alice.remaining()] == ["pasta", "roast"]
        assert [lab for lab, _ in bob.remaining()] == ["eggs"]
        assert [lab for lab, _ in unk.remaining()] == ["3 minutes"]

        # Bob cannot cancel Alice's or ~unknown's timers.
        assert bob.cancel_label("pasta") == 0
        assert bob.cancel_all() == 1
        assert bob.remaining() == []
        assert [lab for lab, _ in alice.remaining()] == ["pasta", "roast"]
        assert len(unk.remaining()) == 1

        # ~unknown cannot cancel Alice's timers.
        assert unk.cancel_label("roast") == 0
        assert unk.cancel_all() == 1
        assert unk.remaining() == []
        assert [lab for lab, _ in alice.remaining()] == ["pasta", "roast"]

        # Alice can cancel her own timers.
        assert alice.cancel_label("pasta") == 1
        assert [lab for lab, _ in alice.remaining()] == ["roast"]
    finally:
        asyncio.run(sched.shutdown())


# ------------------------------------------------------------------ quiet timers


def test_quiet_timers_store_no_label_and_announce_labelless_on_ws_and_ha(tmp_path: Path) -> None:
    db = tmp_path / "timers.sqlite"
    clk = _Clock(1000.0)
    ha_texts: list[str] = []

    async def case() -> None:
        sched = PersistentTimerScheduler(
            db,
            clock=clk,
            mode=AnnounceMode.WS_THEN_HA,
            announcer=lambda text: (ha_texts.append(text) or True), may_say_hosted=lambda: False
        )
        try:
            q_ws = DeviceTimers(sched, "dev-ws", owner=UNKNOWN_OWNER, quiet=True)
            q_ha = DeviceTimers(sched, "dev-ha", owner=UNKNOWN_OWNER, quiet=True)
            q_ws.set(10, "TOP_SECRET_WS_LABEL")
            q_ha.set(10, "TOP_SECRET_HA_LABEL")

            # Labels must never be written to SQLite.
            with sqlite3.connect(db) as raw:
                rows = raw.execute("SELECT device_id, owner, label, quiet FROM timers ORDER BY id").fetchall()
                assert rows == [
                    ("dev-ws", UNKNOWN_OWNER, "", 1),
                    ("dev-ha", UNKNOWN_OWNER, "", 1),
                ]
            _assert_absent(tmp_path, b"TOP_SECRET_WS_LABEL", b"TOP_SECRET_HA_LABEL")

            clk.t = 1010.0
            conn = _FakeConn()
            await sched.register_connection("dev-ws", conn, owner=lambda: UNKNOWN_OWNER)
            await sched.deliver_due("dev-ws")
            assert len(conn.sent) == 1
            note = conn.sent[0]
            assert isinstance(note, m.Notify)
            assert note.text == "Your timer is done."
            assert note.label is None
            assert note.duration_s == 10
            assert "label" not in m.to_dict(note)

            await sched.deliver_due("dev-ha")
            assert ha_texts == ["Your timer is done."]
        finally:
            await sched.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ private & OTR dispatch refusal


@pytest.mark.parametrize("mode", ["private", "off_the_record"])
def test_private_and_otr_refuse_all_four_timer_tools_and_write_nothing(tmp_path: Path, mode: str) -> None:
    db = tmp_path / "timers.sqlite"
    sched = PersistentTimerScheduler(db, may_say_hosted=lambda: False)
    mem = MemoryPolicy(LogMemory(tmp_path / "mem.sqlite"))
    try:
        dec = decide_turn(ceiling="adult", user="Alice", mode=mode, guest_hint=False)
        offered_names = {t.name for t in offered_tools(decision=dec)}
        assert TIMER_TOOLS == frozenset({"set_timer", "query_timer", "list_timers", "cancel_timer"})
        assert not (offered_names & TIMER_TOOLS)

        timers = DeviceTimers(sched, "hh-alice", owner="alice", quiet=False)
        ctx = ToolContext(_FakeAssistant(timers), mem, "Alice", "s1", private=dec.holds_private, no_store=dec.no_store)

        for name, args in (
            ("set_timer", {"seconds": 30, "label": "secret-private-timer"}),
            ("query_timer", {}),
            ("list_timers", {}),
            ("cancel_timer", {}),
        ):
            out = dispatch_tool(name, args, ctx, decision=dec)
            assert out == REFUSED_PRIVATE_TIMER

        with sqlite3.connect(db) as raw:
            assert raw.execute("SELECT COUNT(*) FROM timers").fetchone() == (0,)
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert b"secret-private-timer" not in path.read_bytes()

        # The old ephemeral branch is removed from DeviceTimers and PersistentTimerScheduler.set_timer.
        with pytest.raises(TypeError):
            DeviceTimers(sched, "hh-alice", ephemeral=True)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            sched.set_timer("hh-alice", 10, "x", ephemeral=True)  # type: ignore[call-arg]
    finally:
        mem.close()
        asyncio.run(sched.shutdown())


# ------------------------------------------------------------------ open_items scoping & redaction


def test_open_items_scoped_to_owner_and_hides_labels_for_guest_unknown_and_child(tmp_path: Path) -> None:
    db = tmp_path / "timers.sqlite"
    clk = _Clock(1000.0)
    sched = PersistentTimerScheduler(db, clock=clk, may_say_hosted=lambda: False)
    try:
        DeviceTimers(sched, "matrix-gw", owner="alice", quiet=False).set(120, "pasta")
        DeviceTimers(sched, "matrix-gw", owner="bob", quiet=False).set(300, "roast")
        DeviceTimers(sched, "matrix-gw", owner=UNKNOWN_OWNER, quiet=True).set(180, "guest-secret")
        DeviceTimers(sched, "hh-kid", owner="sam", quiet=True).set(240, "kid-secret")
        # Even if a row with a label existed in SQLite for ~unknown, quiet=True must never leak the label.
        with sqlite3.connect(db) as raw:
            raw.execute(
                "INSERT INTO timers(device_id, owner, label, duration_s, due_epoch, fired, quiet, attempts) "
                "VALUES ('matrix-gw', ?, 'planted-secret', 60, 1060.0, 0, 0, 0)",
                (UNKNOWN_OWNER,),
            )

        alice_items = sched.open_items("matrix-gw", owner="alice", quiet=False)
        assert len(alice_items) == 1
        assert "pasta" in alice_items[0] and "2 minutes" in alice_items[0]
        assert "roast" not in " ".join(alice_items)

        bob_items = sched.open_items("matrix-gw", owner="bob", quiet=False)
        assert len(bob_items) == 1
        assert "roast" in bob_items[0] and "pasta" not in " ".join(bob_items)

        unk_items = sched.open_items("matrix-gw", owner=UNKNOWN_OWNER, quiet=True)
        joined_unk = " ".join(unk_items)
        assert len(unk_items) == 2
        assert "guest-secret" not in joined_unk
        assert "planted-secret" not in joined_unk
        assert "pasta" not in joined_unk
        assert "1 minute" in joined_unk and "3 minutes" in joined_unk

        kid_items = sched.open_items("hh-kid", owner="sam", quiet=True)
        assert len(kid_items) == 1
        assert "kid-secret" not in kid_items[0] and "4 minutes" in kid_items[0]
    finally:
        asyncio.run(sched.shutdown())


# ------------------------------------------------------------------ un-claim, retry, backoff, cap


def test_default_backoff_formula() -> None:
    assert default_backoff_s(1) == 10.0
    assert default_backoff_s(2) == 20.0
    assert default_backoff_s(3) == 40.0
    assert default_backoff_s(4) == 80.0
    assert default_backoff_s(5) == 160.0
    assert default_backoff_s(6) == 300.0
    assert default_backoff_s(10) == 300.0


def test_announcer_failing_twice_then_succeeding_unclaims_and_delivers_once(tmp_path: Path) -> None:
    db = tmp_path / "timers.sqlite"
    clk = _Clock(1000.0)
    calls: list[str] = []

    def flaky_announcer(text: str) -> bool:
        calls.append(text)
        return len(calls) >= 3

    async def case() -> None:
        sched = PersistentTimerScheduler(
            db,
            clock=clk,
            mode=AnnounceMode.HA_ONLY,
            announcer=flaky_announcer,
            backoff_fn=lambda _: 0.02, may_say_hosted=lambda: False
        )
        try:
            sched.start(asyncio.get_running_loop())
            tid = DeviceTimers(sched, "hh-alice", owner="alice", quiet=False).set(1, "tea")
            await asyncio.sleep(0)
            clk.t = 1001.0

            await sched._try_fire(tid)
            with sqlite3.connect(db) as raw:
                assert raw.execute("SELECT fired, attempts FROM timers WHERE id = ?", (tid,)).fetchone() == (
                    TIMER_PENDING, 1
                )

            # Wait for scheduled retries to complete (2nd fails, 3rd succeeds).
            deadline = asyncio.get_running_loop().time() + 2.0
            while len(calls) < 3 and asyncio.get_running_loop().time() < deadline:
                clk.t += 0.05
                await asyncio.sleep(0.02)

            assert len(calls) == 3
            assert calls[-1] == "Your tea timer is done."
            with sqlite3.connect(db) as raw:
                assert raw.execute("SELECT fired, attempts FROM timers WHERE id = ?", (tid,)).fetchone() == (
                    TIMER_FIRED, 2
                )
            # No further delivery after success.
            await asyncio.sleep(0.08)
            assert len(calls) == 3
        finally:
            await sched.shutdown()

    asyncio.run(case())


def test_no_target_grows_attempts_then_gives_up_at_cap_and_logs_ids_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db = tmp_path / "timers.sqlite"
    clk = _Clock(1000.0)

    async def case() -> None:
        sched = PersistentTimerScheduler(
            db,
            clock=clk,
            mode=AnnounceMode.WS_THEN_HA,
            announcer=None,
            max_attempts=6,
            backoff_fn=lambda _: 10.0, may_say_hosted=lambda: False
        )
        try:
            tid = DeviceTimers(sched, "hh-alice", owner="alice", quiet=False).set(5, "SECRET_CAP_LABEL")
            clk.t = 1005.0

            for expected_attempts in range(1, 6):
                await sched._try_fire(tid, ignore_backoff=True)
                with sqlite3.connect(db) as raw:
                    assert raw.execute("SELECT fired, attempts FROM timers WHERE id = ?", (tid,)).fetchone() == (
                        TIMER_PENDING, expected_attempts
                    )

            with caplog.at_level(logging.ERROR, logger="core_py.timers"):
                await sched._try_fire(tid, ignore_backoff=True)

            with sqlite3.connect(db) as raw:
                assert raw.execute("SELECT fired, attempts FROM timers WHERE id = ?", (tid,)).fetchone() == (
                    ENTRY_GAVE_UP, 6
                )
            err_recs = [r for r in caplog.records if r.levelno == logging.ERROR]
            assert len(err_recs) == 1
            msg = err_recs[0].getMessage()
            assert f"timer={tid}" in msg and "hh-alice" in msg
            assert "SECRET_CAP_LABEL" not in caplog.text

            # Gave-up timers are not shown as running and do not fire again.
            assert DeviceTimers(sched, "hh-alice", owner="alice").remaining() == []
            await sched._try_fire(tid, ignore_backoff=True)
            assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1
        finally:
            await sched.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ delivery modes & late text & busy speaker


def test_ws_then_ha_order_idle_ws_skips_ha_and_no_ws_or_failed_ws_uses_ha(tmp_path: Path) -> None:
    clk = _Clock(1000.0)
    ha_calls: list[str] = []

    async def case() -> None:
        sched = PersistentTimerScheduler(
            tmp_path / "timers.sqlite",
            clock=clk,
            mode=AnnounceMode.WS_THEN_HA,
            announcer=lambda text: (ha_calls.append(text) or True), may_say_hosted=lambda: False
        )
        try:
            t_ws = DeviceTimers(sched, "dev-1", owner="alice").set(5, "ws-first")
            t_no_ws = DeviceTimers(sched, "dev-2", owner="alice").set(5, "ha-fallback")
            DeviceTimers(sched, "dev-3", owner="alice").set(5, "broken-ws")
            clk.t = 1005.0

            good_conn = _FakeConn()
            bad_conn = _FakeConn(fail=True)
            await sched.register_connection("dev-1", good_conn, owner=lambda: "alice")
            await sched.register_connection("dev-3", bad_conn, owner=lambda: "alice")

            # register_connection delivers overdue timers in background tasks: let them finish first.
            await asyncio.gather(*list(sched._bg_tasks))

            # dev-1 has idle WS -> WS gets it, HA never called for it.
            assert len(good_conn.sent) == 1
            assert "Your ws-first timer is done." not in ha_calls
            assert sched._peek(t_ws) is None  # delivered, no longer pending

            # dev-3 has a WS that raises -> falls back to HA once.
            assert ha_calls == ["Your broken-ws timer is done."]

            # dev-2 has no WS at all -> HA called once.
            await sched._try_fire(t_no_ws)
            assert ha_calls == ["Your broken-ws timer is done.", "Your ha-fallback timer is done."]
        finally:
            await sched.shutdown()

    asyncio.run(case())


def test_ha_only_and_ws_only_modes(tmp_path: Path) -> None:
    clk = _Clock(1000.0)
    ha_only_calls: list[str] = []
    ws_only_ha_calls: list[str] = []

    async def case() -> None:
        s_ha = PersistentTimerScheduler(
            tmp_path / "ha.sqlite",
            clock=clk,
            mode=AnnounceMode.HA_ONLY,
            announcer=lambda text: (ha_only_calls.append(text) or True), may_say_hosted=lambda: False
        )
        s_ws = PersistentTimerScheduler(
            tmp_path / "ws.sqlite",
            clock=clk,
            mode=AnnounceMode.WS_ONLY,
            announcer=lambda text: (ws_only_ha_calls.append(text) or True), may_say_hosted=lambda: False
        )
        try:
            t1 = DeviceTimers(s_ha, "hh-alice", owner="alice").set(5, "tea")
            t2 = DeviceTimers(s_ws, "hh-alice", owner="alice").set(5, "coffee")
            clk.t = 1005.0

            # ha_only: even with idle WS connected, WS gets nothing and HA gets it once.
            conn_ha = _FakeConn()
            await s_ha.register_connection("hh-alice", conn_ha, owner=lambda: "alice")
            await s_ha._try_fire(t1)
            assert conn_ha.sent == []
            assert ha_only_calls == ["Your tea timer is done."]

            # ws_only: with no WS connected, timer stays pending and HA is never called.
            await s_ws._try_fire(t2)
            assert ws_only_ha_calls == []
            with sqlite3.connect(tmp_path / "ws.sqlite") as raw:
                assert raw.execute("SELECT fired, attempts FROM timers WHERE id = ?", (t2,)).fetchone() == (0, 0)

            # Once WS connects, ws_only delivers via WS and still never touches HA.
            conn_ws = _FakeConn()
            await s_ws.register_connection("hh-alice", conn_ws, owner=lambda: "alice")
            await s_ws.deliver_due("hh-alice")
            assert len(conn_ws.sent) == 1
            assert ws_only_ha_calls == []
        finally:
            await s_ha.shutdown()
            await s_ws.shutdown()

    asyncio.run(case())


def test_late_text_threshold_and_busy_speaker_skips_tts_but_sends_phone_notify(tmp_path: Path) -> None:
    clk = _Clock(1000.0)
    player = "media_player.living_room_sonos"
    ha = _FakeHA(states={player: {"state": "playing", "attributes": {"source": "TV"}}})
    cfg = AnnounceConfig(
        notify="notify.mobile_app_fake",
        tts_engine="tts.fake",
        media_player=player,
        when_busy="skip",
    )

    async def case() -> None:
        sched = PersistentTimerScheduler(
            tmp_path / "timers.sqlite",
            clock=clk,
            mode=AnnounceMode.HA_ONLY,
            announcer=Announcer(ha, cfg),
            late_after_s=30.0, may_say_hosted=lambda: False
        )
        try:
            t_ontime = DeviceTimers(sched, "hh-alice", owner="alice").set(10, "eggs")
            t_late = DeviceTimers(sched, "hh-alice", owner="alice").set(10, "pasta")
            t_late_quiet = DeviceTimers(sched, "hh-alice", owner=UNKNOWN_OWNER, quiet=True).set(10, "hidden")

            clk.t = 1020.0  # 10s overdue <= 30s -> on time
            await sched._try_fire(t_ontime)

            clk.t = 1050.0  # 40s overdue > 30s -> late
            await sched._try_fire(t_late)
            await sched._try_fire(t_late_quiet)

            assert ha.sent == [
                ("POST", "/api/services/notify/mobile_app_fake", {"message": "Your eggs timer is done."}),
                ("POST", "/api/services/notify/mobile_app_fake", {"message": "Your pasta timer is done (late)."}),
                ("POST", "/api/services/notify/mobile_app_fake", {"message": "Your timer is done (late)."}),
            ]
        finally:
            await sched.shutdown()

    asyncio.run(case())


def test_a_shared_device_keeps_its_timers_and_a_session_hears_its_own(tmp_path: Path) -> None:
    raw = _raw_cfg(tmp_path, devices=[{"device_id": "kitchen", "token_sha256": _sha("k"), "ceiling": "household"}])
    brain = HouseholdBrain(parse_config(raw, environ={}))

    async def run() -> None:
        device = next(iter(brain._cfg.web_devices().values()))
        first, second = _FakeConn(), _FakeConn()
        await brain.on_connect(device, first)
        brain.timers.set_timer("kitchen", 600, "tea", owner=DEVICE_OWNER)
        brain.on_disconnect(device, first)
        await brain.on_connect(device, second)
        assert brain.timers._idle_targets("kitchen", DEVICE_OWNER) == [second]
        session = brain._sessions[id(second)].session_id
        assert brain.timers._idle_targets("kitchen", f"~unknown:{session}") == [second]
        assert brain.timers._idle_targets("kitchen", "~unknown:s-someone-else") == []
        await brain.shutdown()

    asyncio.run(run())
