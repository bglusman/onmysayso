"""Deterministic regression tests for late ``turn_log.private_context`` and truthful memory-access facts."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import test_memory_access_table as tbl  # noqa: E402
from household.brain import HouseholdAgent  # noqa: E402
from household.decisions import (  # noqa: E402
    MemoryKeepFacts,
    MemoryReadsFacts,
    MemoryStartFacts,
    MemoryVisibilityFacts,
    decide,
)
from web_client.server import create_app  # noqa: E402


class _LatePrivateGen:
    """Marks ``turn_log.private_context = True`` during ``gen.close()``, after the loop runs turn-end cleanup."""

    def __init__(self, inner: Iterator[Any], turn_log: Any, at_cleanup: threading.Event, marked: threading.Event) -> None:
        self._inner = inner
        self._turn_log = turn_log
        self._at_cleanup = at_cleanup
        self._marked = marked

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        return next(self._inner)

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            if self._at_cleanup.wait(timeout=2.0):
                self._turn_log.private_context = True
            self._marked.set()


def test_memory_access_fact_records_have_no_defaults() -> None:
    for cls in (MemoryReadsFacts, MemoryVisibilityFacts, MemoryStartFacts, MemoryKeepFacts):
        assert all(f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
                   for f in dataclasses.fields(cls))


def test_memory_keep_rejects_unevaluated_required_zone_answers() -> None:
    with pytest.raises(ValueError, match="zone_can_store"):
        decide("memory_access", MemoryKeepFacts(
            storable=True, keeps_all=False, zone_can_store=None, place_keeps=None,
            save_requests=False, has_trace=False, history_all_storable=True, history_traceable_all=True,
        ))
    with pytest.raises(ValueError, match="place_keeps"):
        decide("memory_access", MemoryKeepFacts(
            storable=False, keeps_all=True, zone_can_store=None, place_keeps=None,
            save_requests=False, has_trace=False, history_all_storable=True, history_traceable_all=True,
        ))


@pytest.mark.parametrize(("speaker", "zone", "save_everyone", "expect_refused", "expect_stored"), [
    ("adult", "default", False, False, True),
    # The zone was asked before the turn turned out private, so "refused" is not set (as before the move); the zone still keeps it out.
    ("adult", "no_priv", True, False, False),
])
def test_late_private_context_updates_visibility_and_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    speaker: str,
    zone: str,
    save_everyone: bool,
    expect_refused: bool,
    expect_stored: bool,
) -> None:
    cfg_kw, identify, acct, hint, voice = tbl._speaker_setup(speaker)
    cfg, brain, zone_db = tbl._make_config(tmp_path, zone=zone, save_everyone=save_everyone, **cfg_kw)
    brain._local_llm = tbl._StubModel("local:local-stub")

    at_cleanup = threading.Event()
    marked = threading.Event()
    orig_run_turn = HouseholdAgent.run_turn
    orig_set_waiting = brain.timers.set_waiting_on_tool

    def _wrapped_run_turn(self: HouseholdAgent, *args: Any, **kwargs: Any) -> Iterator[Any]:
        return _LatePrivateGen(orig_run_turn(self, *args, **kwargs), kwargs["turn_log"], at_cleanup, marked)

    def _wrapped_set_waiting(device_id: str, conn: Any, *, waiting: bool) -> None:
        orig_set_waiting(device_id, conn, waiting=waiting)
        if not waiting and not at_cleanup.is_set():
            at_cleanup.set()
            assert marked.wait(timeout=2.0)

    monkeypatch.setattr(HouseholdAgent, "run_turn", _wrapped_run_turn)
    monkeypatch.setattr(brain.timers, "set_waiting_on_tool", _wrapped_set_waiting)

    async def _run() -> tuple[list[Any], list[tuple[str, str, str, str]]]:
        app = create_app(cfg)
        await brain.startup()
        try:
            conn = tbl._Conn(app)
            await conn.open_gateway(smoke=False, identify=identify)
            try:
                before = tbl._db_events(brain, zone_db)
                await conn.say("Is the kitchen light on?", account=acct, hint=hint, voice=voice)
                hist = tbl._all_history_turns(brain)
            finally:
                await conn.close()
        finally:
            await brain.shutdown()
        after = tbl._db_events(brain, zone_db)
        return hist, after[len(before):]

    hist, new_events = asyncio.run(_run())
    assert at_cleanup.is_set() and marked.is_set()
    assert len(hist) == 1
    assert hist[0].visibility == "person"
    assert hist[0].refused is expect_refused
    if expect_stored:
        assert new_events and all(ev[1] == "person" for ev in new_events)
    else:
        assert not new_events
