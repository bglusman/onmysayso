"""Tests for alarms and reminders: parsing, AM/PM, DST, ring-again, snooze, stop, privacy, policy, and scenes."""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import sqlite3
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from onmysayso_memory.memory import LogMemory, MemoryPolicy
from onmysayso_protocol import messages as m
from onmysayso_tools.alarm_skills import (
    _tidy_label,
    ALARM_SKILL,
    REMIND_OTHERS_DECISION,
    REMINDER_SKILL,
    RemindOthersFacts,
    handle_ringing,
)
from onmysayso_tools.alarm_time import next_occurrence, parse_when, resolve_local_dt, resolve_when
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes
from onmysayso_tools.form import ChoiceQuestion, FormContext, FormKey, FormStore, FormTurnCall, HandOnCounter
from onmysayso_tools.skill_spec import SkillResult, SkillStatus
from onmysayso_tools.timer_routes import parse_set_timer_args
from onmysayso_tools.tools import ToolContext

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.authority import SkillRegistry, dispatch_skill, skill_refusal  # noqa: E402
from household.config import AnnounceMode, parse_config  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402
from household.timers import (  # noqa: E402
    ALARM_RING_INTERVAL_S,
    ALARM_RING_MAX_COUNT,
    ALARM_RING_MAX_S,
    ENTRY_RINGING,
    TIMER_FIRED,
    TIMER_PENDING,
    DeviceTimers,
    PersistentTimerScheduler,
)

NY = ZoneInfo("America/New_York")


def _ep(y: int, mo: int, d: int, h: int, mi: int, tz: ZoneInfo = NY, *, fold: int = 0) -> float:
    return dt.datetime(y, mo, d, h, mi, tzinfo=tz, fold=fold).timestamp()


class _FakeClock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _FakeConn:
    def __init__(self, *, busy: bool = False) -> None:
        self.busy = busy
        self.sent: list[m.ServerMessage] = []

    async def send_msg(self, msg: m.ServerMessage) -> None:
        self.sent.append(msg)


class _FakeAssistant:
    def __init__(self, timers: DeviceTimers) -> None:
        self.timers = timers


class _FakeDecisionClient:
    def __init__(self, answer: dict[str, str | None] | None) -> None:
        self.answer = answer
        self.calls: list[dict[str, ChoiceQuestion]] = []

    def choose_many(self, questions: dict[str, ChoiceQuestion], state: dict[str, Any], /) -> dict[str, str | None] | None:
        self.calls.append(dict(questions))
        return self.answer


def _run_skill(
    skill: Any,
    text: str,
    timers: DeviceTimers,
    *,
    tmp_path: Path,
    store: FormStore,
    key: FormKey,
    decision_client: Any = None,
    open_only: bool = False,
) -> Any:
    ctx = ToolContext(assistant=_FakeAssistant(timers), memory=MemoryPolicy(LogMemory(tmp_path / "mem.sqlite")), user="alice", session="s1")
    fctx = FormContext(key=key, extra=timers.alarm_env())
    call = FormTurnCall(
        text=text,
        ctx=fctx,
        dispatch=lambda args: dispatch_skill(skill, args, ctx, decision=decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)),
        decision_client=decision_client,
        store=store,
        handons=HandOnCounter(),
        open_only=open_only,
    )
    assert skill.form is not None and skill.form.run_turn is not None
    return skill.form.run_turn(call)


# ------------------------------------------------------------------ time parsing, AM/PM, DST


def test_parse_alarm_examples_and_past_time_moves_to_tomorrow() -> None:
    now = _ep(2026, 6, 10, 9, 0)  # Wednesday 09:00 EDT
    pw = parse_when("wake me at 6:30", now_epoch=now, tz_name="America/New_York", wake_hint=True)
    due, spoken, adj = resolve_when(pw, now_epoch=now, tz_name="America/New_York")
    assert not adj and spoken == "6:30 tomorrow morning"
    assert dt.datetime.fromtimestamp(due, NY) == dt.datetime(2026, 6, 11, 6, 30, tzinfo=NY)

    pw2 = parse_when("set an alarm for seven tomorrow", now_epoch=now, tz_name="America/New_York")
    _, spoken2, _ = resolve_when(pw2, now_epoch=now, tz_name="America/New_York")
    assert spoken2 == "7:00 tomorrow morning"

    pw3 = parse_when("every weekday at 7", now_epoch=now, tz_name="America/New_York")
    due3, spoken3, _ = resolve_when(pw3, now_epoch=now, tz_name="America/New_York")
    assert spoken3 == "7:00 AM every weekday"
    assert dt.datetime.fromtimestamp(due3, NY).date() == dt.date(2026, 6, 11)


def test_never_guess_ampm_for_one_to_six_and_twelve() -> None:
    now = _ep(2026, 6, 10, 9, 0)
    for phrase in ("set an alarm for 5", "remind sam at five to feed the cat", "alarm for 3:15", "set an alarm for 12"):
        pw = parse_when(phrase, now_epoch=now, tz_name="America/New_York")
        assert pw.kind == "ambiguous_ampm", phrase


def test_reminder_relative_weekday_and_recurring_evening() -> None:
    now = _ep(2026, 6, 10, 9, 0)  # Wednesday
    pw_rel = parse_when("in twenty minutes", now_epoch=now, tz_name="America/New_York")
    assert pw_rel.kind == "relative" and pw_rel.seconds == 1200

    pw_fri = parse_when("call the clinic on Friday at 9", now_epoch=now, tz_name="America/New_York")
    due_fri, spoken_fri, _ = resolve_when(pw_fri, now_epoch=now, tz_name="America/New_York")
    assert dt.datetime.fromtimestamp(due_fri, NY) == dt.datetime(2026, 6, 12, 9, 0, tzinfo=NY)
    assert "Friday" in spoken_fri and "9:00 AM" in spoken_fri

    pw_tue = parse_when("every Tuesday evening put the bins out", now_epoch=now, tz_name="America/New_York", allow_period_default=True)
    due_tue, spoken_tue, _ = resolve_when(pw_tue, now_epoch=now, tz_name="America/New_York")
    assert dt.datetime.fromtimestamp(due_tue, NY).weekday() == 1 and dt.datetime.fromtimestamp(due_tue, NY).hour == 18
    assert "every Tuesday" in spoken_tue


def test_dst_spring_forward_gap_and_fall_back_fold() -> None:
    # Spring forward: 2026-03-08 02:30 does not exist in America/New_York -> adjusted to 03:00 EDT
    gap_dt, adjusted = resolve_local_dt(dt.date(2026, 3, 8), 2, 30, NY)
    assert adjusted is True
    assert (gap_dt.date(), gap_dt.hour, gap_dt.minute) == (dt.date(2026, 3, 8), 3, 0)

    # Fall back: 2026-11-01 01:30 occurs twice (fold=0 EDT, fold=1 EST)
    f0 = _ep(2026, 11, 1, 1, 30, fold=0)
    f1 = _ep(2026, 11, 1, 1, 30, fold=1)
    assert f1 - f0 == 3600.0
    before_dt, adj1 = resolve_local_dt(dt.date(2026, 11, 1), 1, 30, NY, after_epoch=f0 - 600)
    between_dt, adj2 = resolve_local_dt(dt.date(2026, 11, 1), 1, 30, NY, after_epoch=f0 + 600)
    assert not adj1 and before_dt.timestamp() == f0
    assert not adj2 and between_dt.timestamp() == f1

    # Repeating daily alarm after firing at fold=0 must jump to NEXT day, never ring twice on fall-back night
    nxt, _ = next_occurrence("01:30", "daily", "America/New_York", after_epoch=f0, allow_today_past_fold=False)
    assert dt.datetime.fromtimestamp(nxt, NY).date() == dt.date(2026, 11, 2)


# ------------------------------------------------------------------ disambiguation & security alarms


def test_alarm_timer_and_security_alarm_separation(tmp_path: Path) -> None:
    clock = _FakeClock(_ep(2026, 6, 10, 9, 0))
    sched_stub = type("S", (), {"alarm_env": lambda self: {"now_epoch": clock.now, "tz_name": "America/New_York", "known_people": {}, "can_remind_others": True}})()
    store = FormStore()
    key = FormKey("dev", "alice")
    for sec in ("arm the alarm", "disarm the security alarm", "turn on the house alarm", "check the smoke alarm", "alarm system status", "set a timer for 5 minutes"):
        out = _run_skill(ALARM_SKILL, sec, sched_stub, tmp_path=tmp_path, store=store, key=key)  # type: ignore[arg-type]
        assert out.reason == "not_alarm", sec
    assert parse_set_timer_args("set an alarm for 7 tomorrow") is None
    assert "alarms" in BUILTIN_ROUTE_NAMES and "reminders" in BUILTIN_ROUTE_NAMES
    assert {s.name for s in load_builtin_routes(("alarms", "reminders"))} == {"alarms", "reminders"}


# ------------------------------------------------------------------ scheduler: ring, snooze, stop, missed, outage, clock-back, migrate


def test_alarm_rings_every_minute_for_ten_minutes_then_stops(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = _FakeClock(_ep(2026, 6, 10, 6, 29))
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        conn = _FakeConn()
        await sched.register_connection("dev1", conn, owner=lambda: "alice")
        eid = sched.set_entry("dev1", kind="alarm", due_epoch=clock.now + 60, owner="alice", wall_time="06:30")

        for i in range(ALARM_RING_MAX_COUNT):
            clock.now = _ep(2026, 6, 10, 6, 30) + i * ALARM_RING_INTERVAL_S
            await sched._try_fire(eid)
        assert len(conn.sent) == ALARM_RING_MAX_COUNT
        assert all(isinstance(x, m.Notify) and "6:30 AM alarm is ringing" in x.text for x in conn.sent)
        assert not sched.is_ringing("dev1")
        with sqlite3.connect(tmp_path / "timers.sqlite") as db:
            assert db.execute("SELECT fired FROM timers WHERE id = ?", (eid,)).fetchone()[0] == TIMER_FIRED
        await sched.shutdown()

    asyncio.run(scenario())


def test_alarm_snooze_preserves_recurrence_and_stop_advances_after_outage(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = _FakeClock(_ep(2026, 6, 10, 6, 59))  # Wed
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        conn = _FakeConn()
        await sched.register_connection("dev1", conn, owner=lambda: "alice")
        eid = sched.set_entry("dev1", kind="alarm", due_epoch=_ep(2026, 6, 10, 7, 0), owner="alice", wall_time="07:00", recur="weekdays")

        clock.now = _ep(2026, 6, 10, 7, 0)
        await sched._try_fire(eid)
        assert sched.is_ringing("dev1")

        # Snooze default 9 min
        alice = DeviceTimers(sched, "dev1", "alice")
        assert handle_ringing(_FakeAssistant(alice), "snooze") == "Alarm snoozed for 9 minutes." and not sched.is_ringing("dev1")
        clock.now += 540
        await sched._try_fire(eid)
        assert sched.is_ringing("dev1") and len(conn.sent) == 2

        # Stop advances repeating alarm to Thursday 07:00 (original wall_time preserved, not 07:09)
        assert alice.end_ringing() == "ended" and not sched.is_ringing("dev1")
        rows = sched.list_entries("dev1", kind="alarm", owner="alice")
        assert len(rows) == 1
        assert dt.datetime.fromtimestamp(float(str(rows[0]["due_epoch"])), NY) == dt.datetime(2026, 6, 11, 7, 0, tzinfo=NY)

        # Long outage (30 days): missed told ONCE as late, never piles up
        clock.now = _ep(2026, 7, 11, 12, 0)  # Saturday 12:00
        await sched._try_fire(eid)
        assert isinstance(conn.sent[-1], m.Notify) and "(late)" in conn.sent[-1].text and "missed" in conn.sent[-1].text.lower()
        rows_after = sched.list_entries("dev1", kind="alarm", owner="alice")
        assert len(rows_after) == 1
        nxt_dt = dt.datetime.fromtimestamp(float(str(rows_after[0]["due_epoch"])), NY)
        assert nxt_dt == dt.datetime(2026, 7, 13, 7, 0, tzinfo=NY)  # Monday
        await sched.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize(("said", "seconds", "reply"), [
    ("snooze for 5 minutes", 300, "Alarm snoozed for 5 minutes."),
    ("snooze for an hour", 3600, "Alarm snoozed for 1 hour."),
    ("snooze", 540, "Alarm snoozed for 9 minutes."),
])
def test_snooze_length_matches_what_was_asked(tmp_path: Path, said: str, seconds: int, reply: str) -> None:
    async def scenario() -> None:
        clock = _FakeClock(_ep(2026, 6, 10, 7, 0))
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        await sched.register_connection("dev1", _FakeConn(), owner=lambda: "alice")
        eid = sched.set_entry("dev1", kind="alarm", due_epoch=clock.now, owner="alice", wall_time="07:00")
        await sched._try_fire(eid)
        assert sched.is_ringing("dev1")

        alice = DeviceTimers(sched, "dev1", "alice")
        assert handle_ringing(_FakeAssistant(alice), said) == reply
        assert not sched.is_ringing("dev1")
        rows = sched.list_entries("dev1", kind="alarm", owner="alice")
        assert len(rows) == 1
        assert float(str(rows[0]["due_epoch"])) == pytest.approx(clock.now + seconds)
        await sched.shutdown()

    asyncio.run(scenario())


def test_stop_it_stops_a_ringing_alarm(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = _FakeClock(_ep(2026, 6, 10, 7, 0))
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        await sched.register_connection("dev1", _FakeConn(), owner=lambda: "alice")
        eid = sched.set_entry("dev1", kind="alarm", due_epoch=clock.now, owner="alice", wall_time="07:00")
        await sched._try_fire(eid)
        assert handle_ringing(_FakeAssistant(DeviceTimers(sched, "dev1", "alice")), "stop it") == "Alarm stopped."
        assert not sched.is_ringing("dev1")
        await sched.shutdown()

    asyncio.run(scenario())


def test_model_picked_snooze_uses_default_nine_minutes(tmp_path: Path) -> None:
    from onmysayso_tools.form import FormContext, FormKey, FormStore, FormTurnCall, HandOnCounter

    class _PickSnooze:
        def choose_many(self, *_a: Any, **_kw: Any) -> dict[str, str]:
            return {"action": "snooze"}

    async def scenario() -> None:
        clock = _FakeClock(_ep(2026, 6, 10, 7, 0))
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        await sched.register_connection("dev1", _FakeConn(), owner=lambda: "alice")
        eid = sched.set_entry("dev1", kind="alarm", due_epoch=clock.now, owner="alice", wall_time="07:00")
        await sched._try_fire(eid)
        alice = DeviceTimers(sched, "dev1", "alice")
        calls: list[dict[str, Any]] = []

        def _dispatch(args: dict[str, Any]) -> Any:
            calls.append(args)
            from onmysayso_tools.alarm_skills import ALARM_SKILL
            from onmysayso_tools.skill_spec import SkillResult, SkillStatus
            from onmysayso_tools.tools import ToolContext

            ctx = ToolContext(_FakeAssistant(alice), None, "alice", "s", False, False, "t", False, False)
            return SkillResult(SkillStatus.OK, ALARM_SKILL.run(args, ctx))

        assert ALARM_SKILL.form is not None and ALARM_SKILL.form.run_turn is not None
        ALARM_SKILL.form.run_turn(FormTurnCall(
            text="let me sleep a bit longer",
            ctx=FormContext(key=FormKey(device="dev1", person="alice"), offered=(), room="kitchen", extra={"now_epoch": clock.now, "tz_name": "America/New_York", "alarm_ringing": True}),
            dispatch=_dispatch,
            decision_client=_PickSnooze(),
            store=FormStore(),
            handons=HandOnCounter(),
        ))
        assert calls == [{"action": "snooze", "seconds": 540}]
        rows = sched.list_entries("dev1", kind="alarm", owner="alice")
        assert float(str(rows[0]["due_epoch"])) == pytest.approx(clock.now + 540)
        await sched.shutdown()

    asyncio.run(scenario())


def test_clock_set_back_and_restart_and_legacy_schema_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "timers.sqlite"
    # Pre-create legacy table without alarm/reminder columns
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE timers (id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT NOT NULL, "
            "label TEXT NOT NULL, duration_s INTEGER NOT NULL, due_epoch REAL NOT NULL, fired INTEGER NOT NULL DEFAULT 0)"
        )
        db.execute("INSERT INTO timers(device_id, label, duration_s, due_epoch, fired) VALUES ('dev1','tea',60,?,0)", (_ep(2026, 6, 10, 9, 1),))

    async def scenario() -> None:
        clock = _FakeClock(_ep(2026, 6, 10, 9, 0))
        sched1 = PersistentTimerScheduler(db_path, clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        eid = sched1.set_entry("dev1", kind="alarm", due_epoch=_ep(2026, 6, 10, 9, 30), owner="alice", wall_time="09:30")
        with sqlite3.connect(db_path) as db:
            db.execute("UPDATE timers SET fired = ?, ring_count = 1, ring_until = ? WHERE id = ?", (ENTRY_RINGING, clock.now + ALARM_RING_MAX_S, eid))
        await sched1.shutdown()

        # Restart picks up migrated timer + ringing alarm; clock set back does not fire future alarm early
        sched2 = PersistentTimerScheduler(db_path, clock=clock, mode=AnnounceMode.WS_ONLY, tz_name="America/New_York", may_say_hosted=lambda: False)
        assert sched2.is_ringing("dev1")
        assert len(sched2.remaining("dev1", owner="")) == 1
        eid2 = sched2.set_entry("dev1", kind="alarm", due_epoch=_ep(2026, 6, 10, 10, 0), owner="alice", wall_time="10:00")
        conn = _FakeConn()
        await sched2.register_connection("dev1", conn, owner=lambda: "alice")
        clock.now = _ep(2026, 6, 10, 9, 15)  # clock jumped backwards
        await sched2._try_fire(eid2)
        assert conn.sent == []
        await sched2.shutdown()

    asyncio.run(scenario())


# ------------------------------------------------------------------ privacy & cross-person delivery & policy


def test_reminder_privacy_shared_room_ha_and_cross_person_delivery(tmp_path: Path) -> None:
    ha_spoken: list[str] = []

    async def scenario() -> None:
        clock = _FakeClock(_ep(2026, 6, 10, 9, 0))
        sched = PersistentTimerScheduler(
            tmp_path / "timers.sqlite", clock=clock, mode=AnnounceMode.WS_THEN_HA,
            announcer=lambda t: (ha_spoken.append(t), True)[1], tz_name="America/New_York", may_say_hosted=lambda: False
        )
        # 1. Cross-person reminder for sam delivered in another room (dev2) when sam connects; never sent to alice or HA
        r_cross = sched.set_entry("dev1", kind="reminder", due_epoch=_ep(2026, 6, 10, 9, 5), label="feed the cat", owner="alice", target_owner="sam")
        alice_conn, sam_conn = _FakeConn(), _FakeConn()
        await sched.register_connection("dev1", alice_conn, owner=lambda: "alice")
        clock.now = _ep(2026, 6, 10, 9, 5)
        await sched._try_fire(r_cross)
        assert alice_conn.sent == [] and ha_spoken == []  # not leaked to setter or house speaker
        await sched.register_connection("dev2", sam_conn, owner=lambda: "sam")
        await asyncio.sleep(0.05)
        assert len(sam_conn.sent) == 1 and isinstance(sam_conn.sent[0], m.Notify) and "feed the cat" in sam_conn.sent[0].text

        # 2. Regular reminder in a room with another adult is redacted to "You have a reminder."
        r_shared = sched.set_entry("dev1", kind="reminder", due_epoch=_ep(2026, 6, 10, 9, 10), label="secret errand", owner="alice")
        await sched.register_connection("dev1", _FakeConn(), owner=lambda: "bob")
        clock.now = _ep(2026, 6, 10, 9, 10)
        await sched._try_fire(r_shared)
        assert len(alice_conn.sent) == 1 and isinstance(alice_conn.sent[0], m.Notify)
        assert alice_conn.sent[0].text == "You have a reminder." and "secret" not in alice_conn.sent[0].text

        # 3. HA fallback never leaks reminder text
        r_ha = sched.set_entry("dev3", kind="reminder", due_epoch=_ep(2026, 6, 10, 9, 15), label="doctor visit", owner="alice")
        clock.now = _ep(2026, 6, 10, 9, 15)
        await sched._try_fire(r_ha)
        assert ha_spoken == ["You have a reminder."]

        # 4. Quiet (child/guest/unknown) stores empty label in SQLite
        r_child = sched.set_entry("dev4", kind="reminder", due_epoch=_ep(2026, 6, 10, 9, 20), label="homework", owner="kid", quiet=True)
        with sqlite3.connect(tmp_path / "timers.sqlite") as db:
            assert db.execute("SELECT label FROM timers WHERE id = ?", (r_child,)).fetchone()[0] == ""
        await sched.shutdown()

    asyncio.run(scenario())


def test_rights_tv_private_guest_child_and_remind_others_lua_policy(tmp_path: Path) -> None:
    adult = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    child = decide_turn(ceiling="child", user="Kid", mode="normal", guest_hint=False)
    guest = decide_turn(ceiling="household", user="Visitor", mode="normal", guest_hint=True)
    priv = decide_turn(ceiling="adult", user="Alice", mode="private", guest_hint=False)
    tv = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False,
                     playing=True, turn_source="wake", voice_recognized=False)
    assert skill_refusal(ALARM_SKILL, decision=adult) is None
    assert skill_refusal(ALARM_SKILL, decision=child) is None
    assert skill_refusal(ALARM_SKILL, decision=guest) is None
    assert skill_refusal(ALARM_SKILL, decision=priv) is not None
    assert skill_refusal(ALARM_SKILL, decision=tv) is not None
    assert skill_refusal(REMINDER_SKILL, decision=tv) is not None

    # Default policy: adults only
    dflt = PolicyDispatcher()
    assert dflt.decide(REMIND_OTHERS_DECISION, RemindOthersFacts("adult", False, False, False, False, False)).value.allowed is True  # type: ignore[union-attr]
    for facts in (
        RemindOthersFacts("child", False, False, True, False, False),
        RemindOthersFacts("teen", False, False, False, False, False),
        RemindOthersFacts("adult", True, False, False, False, False),
        RemindOthersFacts("guest", False, True, False, False, False),
        RemindOthersFacts("adult", False, False, False, True, False),
        RemindOthersFacts("adult", False, False, False, False, True),
    ):
        assert dflt.decide(REMIND_OTHERS_DECISION, facts).value.allowed is False  # type: ignore[union-attr]

    # Lua override allows teen; broken Lua fails closed to False
    eng = default_policy_engines()
    allow_teen = PolicyDispatcher(policies={REMIND_OTHERS_DECISION: PolicySpec(engine="lua", source='function decide(f) return {allowed = (f.profile == "adult" or f.profile == "teen")} end')}, engines=eng)
    assert allow_teen.decide(REMIND_OTHERS_DECISION, RemindOthersFacts("teen", False, False, False, False, False)).value.allowed is True  # type: ignore[union-attr]
    broken = PolicyDispatcher(policies={REMIND_OTHERS_DECISION: PolicySpec(engine="lua", source='function decide(f) error("boom") end')}, engines=eng)
    assert broken.decide(REMIND_OTHERS_DECISION, RemindOthersFacts("adult", False, False, False, False, False)).value.allowed is False  # type: ignore[union-attr]


# ------------------------------------------------------------------ form scenes: open AM/PM, model fallback, cancel, change, exact person


def test_full_skill_scenes_ampm_followup_list_cancel_change_and_exact_name(tmp_path: Path) -> None:
    clock = _FakeClock(_ep(2026, 6, 10, 9, 0))
    sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=clock, tz_name="America/New_York", may_say_hosted=lambda: False)
    dt_adult = DeviceTimers(sched, "dev1", "alice", known_people={"sam": "Sam"}, remind_others_fn=lambda: True)
    dt_child = DeviceTimers(sched, "dev1", "kid", quiet=True, known_people={"sam": "Sam"}, remind_others_fn=lambda: False)
    store = FormStore()
    key = FormKey("dev1", "alice")

    # 1. Remind another person with ambiguous hour 5 -> asks AM/PM -> "in the afternoon" -> confirms 5:00 PM
    ask = _run_skill(REMINDER_SKILL, "remind sam at five to feed the cat", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert ask.question == "Did you mean 5 AM or 5 PM?"
    done = _run_skill(REMINDER_SKILL, "in the afternoon", dt_adult, tmp_path=tmp_path, store=store, key=key, open_only=True)
    assert "Reminder for Sam to feed the cat" in done.spoken and "5:00 PM" in done.spoken
    assert len(sched.list_entries("dev1", kind="reminder", owner="sam")) == 1

    # 2. Exact name matching (no fuzzy match: "samm" != "sam")
    unk = _run_skill(REMINDER_SKILL, "remind samm at 5 pm to wave", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "don't know who samm is" in unk.spoken

    # 3. Child denied reminding others
    denied = _run_skill(REMINDER_SKILL, "remind sam at 5 pm to wave", dt_child, tmp_path=tmp_path, store=store, key=FormKey("dev1", "kid"))
    assert "only set reminders for other people for an adult" in denied.spoken

    # 4. Alarm list, cancel, change reminder, negation-safe reminder text
    r_neg = _run_skill(REMINDER_SKILL, "remind me at 4 pm not to forget the milk", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "not to forget the milk" in r_neg.spoken
    r_chg = _run_skill(REMINDER_SKILL, "move my milk reminder to 6 pm", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "6:00 PM" in r_chg.spoken
    assert [r["wall_time"] for r in sched.list_entries("dev1", kind="reminder", owner="alice") if "milk" in str(r["label"])] == ["18:00"]
    r_can = _run_skill(REMINDER_SKILL, "cancel my milk reminder", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "Cancelled reminder" in r_can.spoken
    assert [r["label"] for r in sched.list_entries("dev1", kind="reminder", owner="alice")] == ["feed the cat"]  # hers for Sam is still there

    # 5. Model fallback validates choice strictly
    bad_model = _FakeDecisionClient({"action": "explode"})
    bad = _run_skill(ALARM_SKILL, "anything scheduled for the morning", dt_adult, tmp_path=tmp_path, store=store, key=key, decision_client=bad_model)
    assert bad_model.calls and bad.reason == "not_alarm"
    model = _FakeDecisionClient({"action": "list"})
    listed = _run_skill(ALARM_SKILL, "anything scheduled for the morning", dt_adult, tmp_path=tmp_path, store=store, key=key, decision_client=model)
    assert model.calls and "no alarms" in listed.spoken.lower()

    # 6. handle_ringing handles bare stop & snooze when ringing
    eid = sched.set_entry("dev1", kind="alarm", due_epoch=clock.now - 1, owner="alice", wall_time="09:00")
    with sqlite3.connect(tmp_path / "timers.sqlite") as db:
        db.execute("UPDATE timers SET fired = ? WHERE id = ?", (ENTRY_RINGING, eid))
    assert handle_ringing(_FakeAssistant(dt_adult), "snooze for 5 minutes") == "Alarm snoozed for 5 minutes."
    assert not sched.is_ringing("dev1")
    with sqlite3.connect(tmp_path / "timers.sqlite") as db:
        db.execute("UPDATE timers SET fired = ? WHERE id = ?", (ENTRY_RINGING, eid))
    assert handle_ringing(_FakeAssistant(dt_adult), "stop") == "Alarm stopped."
    assert not sched.is_ringing("dev1")

    # 7. Config timezone validation
    tok = hashlib.sha256(b"tok").hexdigest()
    base = {"version": 1, "state_dir": str(tmp_path / "s"), "devices": [{"device_id": "d", "token_sha256": tok, "user": "Alice", "ceiling": "adult"}],
            "llm": {"url": "http://127.0.0.1:1/v1", "model": "m"}, "ha": {"url": "http://127.0.0.1:2", "token": "t"}}
    assert parse_config({**base, "timezone": "America/New_York"}).timezone == "America/New_York"
    assert parse_config(base).timezone is None
    with pytest.raises(ValueError, match="timezone"):
        parse_config({**base, "timezone": "Mars/Olympus"})
    assert SkillRegistry((ALARM_SKILL, REMINDER_SKILL)).get("alarms") is ALARM_SKILL
    assert isinstance(SkillResult(SkillStatus.OK, "x"), SkillResult)
    # Pending reminder row survives check
    assert TIMER_PENDING == 0


def test_round2_time_formats_questions_cancel_safety_labels_and_past_dates(tmp_path: Path) -> None:
    now = _ep(2026, 6, 10, 9, 0)  # Wednesday 09:00 EDT
    clock = _FakeClock(now)
    sched = PersistentTimerScheduler(tmp_path / "r2.sqlite", clock=clock, tz_name="America/New_York", may_say_hosted=lambda: False)
    dt_adult = DeviceTimers(sched, "dev1", "owner", known_people={}, remind_others_fn=lambda: True)
    store = FormStore()
    key = FormKey("dev1", "owner")

    # 1. ASR and spoken time variants
    for phrase, want_hm in (
        ("remind me at eight p. m. to do laundry", (20, 0)),
        ("remind me at 8 p.m. to do laundry", (20, 0)),
        ("remind me at 8 pm to do laundry", (20, 0)),
        ("remind me at 8 p m to do laundry", (20, 0)),
        ("set an alarm for five in the evening", (17, 0)),
        ("set an alarm for seven at night", (19, 0)),
        ("set an alarm for three in the afternoon", (15, 0)),
        ("set an alarm for eight o'clock am", (8, 0)),
        ("set an alarm for half past six pm", (18, 30)),
        ("set an alarm for quarter to seven pm", (18, 45)),
        ("set an alarm for five thirty pm", (17, 30)),
        ("set an alarm for seventeen hundred", (17, 0)),
        ("set an alarm for eight hundred am", (8, 0)),
        ("set an alarm for five hundred and thirty am", (5, 30)),
        ("set an alarm for one thousand two hundred p. m.", (12, 0)),
        ("set an alarm for noon", (12, 0)),
        ("set an alarm for midnight", (0, 0)),
        ("schedule an alarm after three hours", (12, 0)),
        ("set an alarm for two hours from now", (11, 0)),
        ("remind me in half an hour to check the stove", (9, 30)),
        ("alert me at ten am", (10, 0)),
        ("set a reminder for fifteen minutes to switch laundry", (9, 15)),
        ("remind me tomorrow at ten in the morning to stretch", (10, 0)),
    ):
        pw = parse_when(phrase, now_epoch=now, tz_name="America/New_York", allow_period_default=("remind" in phrase))
        assert pw.kind in ("clock", "relative"), f"{phrase} -> {pw}"
        due, _, _ = resolve_when(pw, now_epoch=now, tz_name="America/New_York")
        got_dt = dt.datetime.fromtimestamp(due, NY)
        assert (got_dt.hour, got_dt.minute) == want_hm, f"{phrase} -> {(got_dt.hour, got_dt.minute)}"

    # 2. Questions never set or cancel
    for q in (
        "is there an alarm at four am",
        "did you set the alarm for five am",
        "how many alarms do i have between six and nine am",
        "just to confirm you set the alarm to go off at eight hundred",
        "next alarm",
    ):
        out = _run_skill(ALARM_SKILL, q, dt_adult, tmp_path=tmp_path, store=store, key=key)
        assert "no alarms set" in out.spoken.lower(), f"{q} -> {out}"
    assert sched.list_entries("dev1", kind="alarm", owner="owner") == []

    # 3. Bare stop/silence/turn off (not ringing) are not claimed; "alarm clock" not claimed
    for bare in ("stop", "silence", "silence please", "stop it", "turn off", "alarm clock"):
        out = _run_skill(ALARM_SKILL, bare, dt_adult, tmp_path=tmp_path, store=store, key=key)
        assert getattr(out, "reason", None) in ("not_alarm", "missing_time"), f"{bare} -> {out}"

    # 4. Past date, past time today, relative-to-event, unsupported recurrence, same-weekday rollover
    past = _run_skill(ALARM_SKILL, "set an alarm for sixth of june two thousand seventeen at five am", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert past.failed and "past" in past.spoken.lower()
    past_today = _run_skill(REMINDER_SKILL, "remind me at four am today to stretch", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert past_today.failed and "passed" in past_today.spoken.lower()
    pw_wed = parse_when("on wednesday at 9 am", now_epoch=now, tz_name="America/New_York")
    due_wed, _, _ = resolve_when(pw_wed, now_epoch=now, tz_name="America/New_York")
    assert dt.datetime.fromtimestamp(due_wed, NY).date() == dt.date(2026, 6, 17)
    for ev in (
        "remind me one hour before the meeting tomorrow morning",
        "remind me the night before my doctor's appointment",
        "remind me thirty minutes early for the call",
        "remind me every other monday at 9 am to send the report",
        "remind me weekly at 9 am to water plants",
    ):
        out = _run_skill(REMINDER_SKILL, ev, dt_adult, tmp_path=tmp_path, store=store, key=key)
        assert getattr(out, "reason", None) in ("relative_to_event", "unsupported_when"), f"{ev} -> {out}"

    # 5. Repetition & label fidelity
    rep = _run_skill(REMINDER_SKILL, "i need a reminder every single day at nine am", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "every day" in rep.spoken
    assert sched.list_entries("dev1", kind="reminder", owner="owner")[-1]["recur"] == "daily"
    dent = _run_skill(REMINDER_SKILL, "remind me at eight p. m. of my dentist appointment", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "Reminder: your dentist appointment" in dent.spoken and ". m" not in dent.spoken and " of " not in dent.spoken
    cal = _run_skill(REMINDER_SKILL, "remind me at seven p. m. about dinner in my calendar", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "dinner" in cal.spoken and "calendar" not in cal.spoken
    half = _run_skill(REMINDER_SKILL, "remind me in half an hour to call the clinic", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "to call the clinic" in half.spoken and "half" not in half.spoken

    # 6. Cancel safety: day/weekday/period filters never wipe unrelated alarms
    sun_ep = _ep(2026, 6, 14, 7, 30)
    mon_ep = _ep(2026, 6, 15, 7, 30)
    eve_ep = _ep(2026, 6, 15, 19, 0)
    sched.set_entry("dev1", kind="alarm", due_epoch=sun_ep, owner="owner", wall_time="07:30")
    sched.set_entry("dev1", kind="alarm", due_epoch=mon_ep, owner="owner", wall_time="07:30")
    sched.set_entry("dev1", kind="alarm", due_epoch=eve_ep, owner="owner", wall_time="19:00")
    _run_skill(ALARM_SKILL, "remove all alarms of sunday", dt_adult, tmp_path=tmp_path, store=store, key=key)
    left = sorted((dt.datetime.fromtimestamp(float(str(r["due_epoch"])), NY).weekday(), r["wall_time"]) for r in sched.list_entries("dev1", kind="alarm", owner="owner"))
    assert left == [(0, "07:30"), (0, "19:00")]
    _run_skill(ALARM_SKILL, "remove alarm of seven thirty am on monday", dt_adult, tmp_path=tmp_path, store=store, key=key)
    left = sorted((dt.datetime.fromtimestamp(float(str(r["due_epoch"])), NY).weekday(), r["wall_time"]) for r in sched.list_entries("dev1", kind="alarm", owner="owner"))
    assert left == [(0, "19:00")]
    sched.set_entry("dev1", kind="alarm", due_epoch=mon_ep, owner="owner", wall_time="07:30")
    _run_skill(ALARM_SKILL, "delete my morning alarm", dt_adult, tmp_path=tmp_path, store=store, key=key)
    left = sorted((dt.datetime.fromtimestamp(float(str(r["due_epoch"])), NY).weekday(), r["wall_time"]) for r in sched.list_entries("dev1", kind="alarm", owner="owner"))
    assert left == [(0, "19:00")]
    wk_out = _run_skill(ALARM_SKILL, "remove six am alarm of whole week", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert wk_out.reason == "unclear_cancel"
    assert len(sched.list_entries("dev1", kind="alarm", owner="owner")) == 1

    # 7. "set the alarm" asks for the time and follow-up sets it; "snooze" works
    ask_t = _run_skill(ALARM_SKILL, "set the alarm", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert ask_t.question == "What time?"
    set_t = _run_skill(ALARM_SKILL, "7:15 am", dt_adult, tmp_path=tmp_path, store=store, key=key, open_only=True)
    assert "7:15" in set_t.spoken
    sn = _run_skill(ALARM_SKILL, "snooze", dt_adult, tmp_path=tmp_path, store=store, key=key)
    assert "no alarm is ringing" in sn.spoken.lower()

    # 8. Form model rejects bad actions & questions; eval script has no hardcoded path or alarm_time import
    q_model = _FakeDecisionClient({"action": "set"})
    q_out = _run_skill(ALARM_SKILL, "is there something ringing tomorrow", dt_adult, tmp_path=tmp_path, store=store, key=key, decision_client=q_model)
    assert q_out.reason == "not_alarm"
    eval_src = (Path(__file__).resolve().parents[2] / "evals" / "alarms" / "run.py").read_text(encoding="utf-8")
    assert "from onmysayso_tools.alarm_time" not in eval_src and "import alarm_time" not in eval_src
    assert "/Users/" not in eval_src and "required=True" in eval_src


@pytest.mark.parametrize(("said", "kept"), [
    ("and name it dance classes", "dance classes"), ("new", ""), ("for", ""), ("notification meeting", "meeting"),
    ("i have a meeting please", "i have a meeting"), ("new shoes", "new shoes"), ("call mom", "call mom"), ("call it a day", "call it a day"),
    ("pick up the new bike", "pick up the new bike"),
])
def test_a_reminder_is_named_without_the_words_of_asking(said: str, kept: str) -> None:
    assert _tidy_label(said) == kept


@pytest.mark.parametrize(("said", "day", "label"), [
    ("remind me tonight that tomorrow is trash day", 10, "tomorrow is trash day"),
    ("remind me tonight to call mom tomorrow", 10, "call mom tomorrow"),
    ("remind me on friday that the plumber comes on monday", 12, "the plumber comes on monday"),
    ("remind me in an hour that tomorrow is a holiday", 10, "tomorrow is a holiday"),
    ("remind me at 5 pm to call mom tomorrow", 11, "call mom"),  # here the day belongs to the time
    ("remind me tomorrow evening to call robin", 11, "call robin"),
])
def test_a_day_inside_the_message_is_not_the_day_of_the_reminder(said: str, day: int, label: str) -> None:
    from evals.alarms.run import _run
    from onmysayso_tools.form import Ask

    out, calls = _run(REMINDER_SKILL, said)
    if not calls:  # "on friday": it asks for the time and keeps the words
        assert isinstance(out, Ask) and out.form.values["label"] == label
        return
    assert dt.datetime.fromtimestamp(calls[0]["due_epoch"], ZoneInfo("America/New_York")).day == day
    assert calls[0]["label"] == label


@pytest.mark.parametrize("said", [
    "remind me the morning of the wedding at 8 am to press my shirt", "remind me the day of the party at 6 pm to buy ice",
    "remind me at 6 pm the night of the party to bring ice",
    "remind me at 8 am the morning of the wedding to press my shirt",
])
def test_the_morning_of_something_is_a_day_we_do_not_know(said: str) -> None:
    from evals.alarms.run import _run

    out, calls = _run(REMINDER_SKILL, said)
    assert calls == [] and getattr(out, "question", "") == "What day is that?"


@pytest.mark.parametrize(("said", "label"), [
    ("remind me of my dentist appointment at 5 pm", "my dentist appointment"), ("remind me at 5 pm of my dentist appointment", "my dentist appointment"),
    ("remind me tomorrow morning of my appointment", "my appointment"),
])
def test_of_still_begins_what_it_is_for(said: str, label: str) -> None:
    from evals.alarms.run import _run

    _, calls = _run(REMINDER_SKILL, said)
    assert [c["label"] for c in calls] == [label]


@pytest.mark.parametrize(("said", "day"), [
    ("remind me on friday at midnight to call", (13, "in the night from Friday to Saturday")), ("remind me at midnight on friday to call", (13, "in the night from Friday to Saturday")),
    ("remind me at midnight tonight to call", (11, "tonight")), ("remind me at midnight to call", (11, "tonight")),
])
def test_midnight_on_a_day_is_the_end_of_it_and_the_answer_says_which_night(said: str, day: tuple[int, str]) -> None:
    from evals.alarms.run import _run

    out, calls = _run(REMINDER_SKILL, said)
    due = dt.datetime.fromtimestamp(calls[0]["due_epoch"], ZoneInfo("America/New_York"))
    assert (due.day, due.hour, due.minute) == (day[0], 0, 0) and day[1] in out.spoken


@pytest.mark.parametrize(("said", "label"), [
    ("remind me tomorrow at ten am to c-c-call mom", "call mom"), ("remind me at five pm to c-call mom", "call mom"),
    ("remind me at five pm to call m-m-mom about the p-p-party", "call mom about the party"), ("remind me at five pm to st-st-start the car", "start the car"),
    ("remind me at five pm to re-read the letter", "re-read the letter"), ("remind me at five pm to wash the t-shirt", "wash the t-shirt"),
    ("remind me at five pm to say so-so", "say so-so"), ("remind me at five pm to say bye bye", "say bye bye"), ("remind me at five pm to buy an x-ray book", "buy an x-ray book"),
])
def test_a_stutter_is_never_said_back(said: str, label: str) -> None:
    from evals.alarms.run import _run

    out, calls = _run(REMINDER_SKILL, said)
    assert [c["label"] for c in calls] == [label]
    assert label in out.spoken


@pytest.mark.parametrize(("first", "answers", "day", "hour"), [
    ("remind me tomorrow to call the dentist", ("at nine",), 11, 9), ("remind me tomorrow to call the dentist", ("ten",), 11, 10),
    ("remind me on friday to pay the rent", ("nine",), 12, 9), ("remind me every monday to put the bins out", ("at eight",), 15, 8),
    ("remind me on my birthday at nine to call bea", ("the 13th",), 13, 9), ("remind me on my birthday to call bea", ("the 13th", "at eleven"), 13, 11),
])
def test_an_hour_given_in_the_evening_for_another_day_is_not_tonights(first: str, answers: tuple[str, ...], day: int, hour: int) -> None:
    zone = "America/New_York"
    now = dt.datetime(2026, 6, 10, 20, 10, tzinfo=ZoneInfo(zone)).timestamp()
    store, sent = FormStore(), []

    def say(text: str) -> None:
        REMINDER_SKILL.form.run_turn(FormTurnCall(  # type: ignore[union-attr,misc]
            text=text, ctx=FormContext(key=FormKey("d", "rina"), extra={"now_epoch": now, "tz_name": zone, "known_people": {}, "can_remind_others": True}),
            dispatch=lambda a: sent.append(dict(a)) or SkillResult(SkillStatus.OK, "ok"), decision_client=None, store=store, handons=HandOnCounter()))

    for text in (first, *answers):
        assert sent == []
        say(text)
    due = dt.datetime.fromtimestamp(sent[0]["due_epoch"], ZoneInfo(zone))
    assert (due.day, due.hour) == (day, hour)
