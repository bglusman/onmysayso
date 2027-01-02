import asyncio
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from onmysayso_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from onmysayso_voice.speakerid.access import Cap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.gateway import DemotionLedger
from household.llm import CancelHandle
from household.memory_view import ConnectionHistory, HistoryTurn, NoMemoryView, memory_for_turn
from household.timers import DeviceTimers, PersistentTimerScheduler


class Target:
    busy = False

    def __init__(self):
        self.messages = []

    async def send_msg(self, message):
        self.messages.append(message)


def test_timer_delivery_requires_matching_owner(tmp_path: Path):
    async def run():
        now = [1000.0]
        scheduler = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=lambda: now[0], may_say_hosted=lambda: False)
        scheduler.start(asyncio.get_running_loop())
        try:
            tid = scheduler.set_timer("gateway", 5, "private label", owner="alice")
            now[0] += 10
            bob, alice = Target(), Target()
            await scheduler.register_connection("gateway", bob, owner=lambda: "bob")
            await scheduler._try_fire(tid)
            assert not bob.messages
            await scheduler.register_connection("gateway", alice, owner=lambda: "alice")
            await scheduler._try_fire(tid)
            assert len(alice.messages) == 1 and not bob.messages
        finally:
            await scheduler.shutdown()
    asyncio.run(run())


def test_timer_creation_is_not_visible_until_turn_commits(tmp_path: Path):
    async def run():
        scheduler = PersistentTimerScheduler(tmp_path / "timers.sqlite", time_scale=0.01, may_say_hosted=lambda: False)
        scheduler.start(asyncio.get_running_loop())
        try:
            turn = DeviceTimers(scheduler, "device", "alice", cancel=CancelHandle())
            turn.set(1, "not committed")
            await asyncio.sleep(0.05)
            assert not scheduler.remaining("device", owner="alice")
            with sqlite3.connect(tmp_path / "timers.sqlite") as db:
                assert db.execute("SELECT count(*) FROM timers").fetchone() == (0,)
            turn.rollback()
            second = DeviceTimers(scheduler, "device", "alice", cancel=CancelHandle())
            second.set(60, "committed")
            second.commit()
            assert scheduler.remaining("device", owner="alice")[0][0] == "committed"
        finally:
            await scheduler.shutdown()
    asyncio.run(run())


def test_demotion_generation_survives_restart(tmp_path: Path):
    path = tmp_path / "demotions.sqlite"
    ledger = DemotionLedger(path)
    assert ledger.generation("gateway", "alice") == 0
    ledger.demote("gateway", "alice")
    ledger.close()
    ledger = DemotionLedger(path)
    try:
        assert ledger.generation("gateway", "alice") == 1
        assert ledger.generation("gateway", "bob") == 0
    finally:
        ledger.close()


def test_teen_can_read_only_own_personal_history(tmp_path: Path):
    store = LogMemory(tmp_path / "memory.sqlite")
    policy = MemoryPolicy(store)
    try:
        policy.append(Event(session_id="s", said_by="Tess", kind="remember", text="tess secret", visibility="person"))
        policy.append(Event(session_id="s", said_by="Other", kind="remember", text="other secret", visibility="person"))
        policy.flush()
        view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s", access=_teen_access(),
                               no_store=False, guest=False, private_reader="Tess")
        assert any(e.text == "tess secret" for e in view.search("secret", Viewer("Tess", local=True)))
        assert not view.search("secret", Viewer("Other", local=True))
        # Whatever a model_route rule answers, an assumed voice does not read them.
        unsure = memory_for_turn(policy, ConnectionHistory(), unsure_whose=True, session_id="s", access=_teen_access(),
                                 no_store=False, guest=False, private_reader="Tess")
        assert not unsure.search("secret", Viewer("Tess", local=True))
    finally:
        policy.close()
        policy._worker.join(timeout=2)
        store.db.close()


@pytest.mark.parametrize("unsure", [True, False])
def test_without_a_memory_an_assumed_voice_does_not_get_a_private_turn_back(tmp_path: Path, unsure: bool):
    """Also when a model_route rule calls the reader local. The core still knows what it asked."""
    history = ConnectionHistory()
    history.add(HistoryTurn("my diary word", "Shall I go on?", said_by="Tess", visibility="person", no_store=False, guest=False))
    access = replace(_teen_access(), caps=_teen_access().caps & ~Cap.MEMORY_READ)
    view = memory_for_turn(None, history, unsure_whose=unsure, session_id="s", access=access, no_store=False, guest=False)
    assert isinstance(view, NoMemoryView)
    tess = Viewer("Tess", local=True)
    assert bool(view.recent(tess)) is not unsure
    with view.allow_core_private():
        assert view.recent(tess)[-1].text == "Shall I go on?"
    assert bool(view.recent(tess)) is not unsure


def test_the_core_still_knows_that_it_asked_an_assumed_voice_something(tmp_path: Path):
    store = LogMemory(tmp_path / "memory.sqlite")
    policy = MemoryPolicy(store)
    try:
        history = ConnectionHistory()
        history.add(HistoryTurn("plan my day", "Shall I go on?", said_by="Tess", visibility="person", no_store=False, guest=False))
        view = memory_for_turn(policy, history, unsure_whose=True, session_id="s", access=_teen_access(),
                               no_store=False, guest=False, private_reader="Tess")
        tess = Viewer("Tess", local=True)
        assert view.recent(tess) == []
        with view.allow_core_private():
            assert view.recent(tess)[-1].text == "Shall I go on?"
        assert view.recent(tess) == []
    finally:
        policy.close()
        policy._worker.join(timeout=2)
        store.db.close()


def _teen_access():
    from household.authority import access_for_turn
    return access_for_turn(ceiling="teen", user="Tess", guest_hint=False)


def test_teen_remember_is_person_visible(tmp_path: Path):
    from onmysayso_tools.tools import ToolContext, _remember

    store = LogMemory(tmp_path / "memory.sqlite")
    policy = MemoryPolicy(store)
    try:
        view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s", access=_teen_access(),
                               no_store=False, guest=False, private_reader="Tess")
        result = _remember(ToolContext(None, view, "Tess", "s", person_visibility=True), {"fact": "private fact"})
        policy.flush()
        assert "just for you" in result
        assert view.search("private fact", Viewer("Tess", local=True))
        assert not view.search("private fact", Viewer("Other", local=True), scope="household")
    finally:
        policy.close()
        policy._worker.join(timeout=2)
        store.db.close()


def test_child_cannot_start_or_join_cloud_review():
    from household.questions import Questions, RoomQuestions

    games = Questions(review_sink=lambda _: None)
    adult = RoomQuestions(games, "gateway", "room", "adult", review_allowed=True)
    child = RoomQuestions(games, "gateway", "room", "child")
    assert "unavailable" in child.command("Start a solo questions playtest")
    assert "cloud model" in adult.command("Start a playtest game of questions")
    assert "unavailable" in child.command("I agree")


def test_reauthentication_requires_strong_voice_evidence():
    from household.gateway import reauth_qualifies

    assert not reauth_qualifies("account", 0.99, 0.0, 0.15)
    assert not reauth_qualifies("voice", None, 0.0, 0.15)
    assert not reauth_qualifies("voice", 0.0, 0.0, 0.0)
    assert not reauth_qualifies("voice", 0.15, 0.0, 0.15)
    assert not reauth_qualifies("voice", float("nan"), 0.0, 0.15)
    assert not reauth_qualifies("both", 0.7, 0.8, 0.15)
    assert reauth_qualifies("both", 0.8, 0.7, 0.15)
    assert reauth_qualifies("voice", 0.6, 0.0, 0.15)
