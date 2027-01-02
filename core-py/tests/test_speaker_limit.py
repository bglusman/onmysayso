"""A gateway's speaker ceiling lowers the core's and never raises it; guests and children get no home questions."""
import sys
from pathlib import Path

import pytest

from onmysayso_tools.outside import TurnOutside
from onmysayso_tools.home import HomeTool
from onmysayso_voice.speakerid.access import PROFILES, Cap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from household.authority import dispatch_tool, offered_tools
from household.gateway import SlotState, SlotView
from household.policy import decide_turn
from household.timers import DeviceTimers, PersistentTimerScheduler, timer_scope


def _decide(ceiling: str, limit: str | None, *, guest_hint: bool = False):
    slot = SlotView(account="@a:example.org", state=SlotState.IDENTIFIED, person="Alex", ceiling=ceiling,
                    caps=PROFILES["adult"])
    return decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=guest_hint, speaker=slot, limit=limit)


@pytest.mark.parametrize("ceiling", ["adult", "teen", "child", "household", "guest", "unknown"])
@pytest.mark.parametrize("limit", ["teen", "restricted"])
def test_a_limit_never_adds_a_capability(ceiling: str, limit: str) -> None:
    before, after = _decide(ceiling, None), _decide(ceiling, limit)
    assert after.access.caps & ~before.access.caps == Cap(0)
    assert after.guest or not before.guest


def test_what_each_limit_leaves() -> None:
    restricted = _decide("adult", "restricted")
    assert restricted.access.caps == PROFILES["unknown"] and restricted.child and restricted.person == "Alex"
    teen = _decide("adult", "teen")
    assert teen.access.profile == "teen" and not teen.allows(Cap.WEB_EGRESS)


def test_a_restricted_household_account_is_a_child_turn_kept_apart_from_its_full_turns() -> None:
    full, restricted = _decide("household", None), _decide("household", "restricted")
    assert restricted.child and restricted.person == "Alex" and restricted.access.caps == PROFILES["unknown"]
    assert restricted.access.profile == "child" != full.access.profile, "the history key is per profile"
    assert timer_scope(decision=full) == ("alex", False) and timer_scope(decision=restricted) == ("alex", True)


def test_a_restricted_guest_account_stays_a_guest_and_gets_a_childs_protections() -> None:
    restricted = _decide("guest", "restricted")
    assert restricted.guest and restricted.child


def test_a_guest_hint_does_not_raise_an_account_with_an_empty_grant() -> None:
    slot = SlotView(account="@a:example.org", state=SlotState.IDENTIFIED, person="Alex", ceiling="unknown", caps=Cap.NONE)
    hinted = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=True, speaker=slot)
    assert hinted.access.caps == Cap.NONE


def test_the_game_needs_the_local_answer_cap_when_offered_and_when_dispatched() -> None:
    class Game:
        def run(self, _args):
            return "played"

    ctx = type("Ctx", (), {"assistant": type("A", (), {"questions": Game()})(), "outside": TurnOutside()})()

    def play(caps: Cap) -> tuple[bool, str]:
        slot = SlotView(account="@a:example.org", state=SlotState.IDENTIFIED, person="Alex", ceiling="adult", caps=caps)
        d = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot)
        return ("questions_game" in {t.name for t in offered_tools(decision=d, questions=Game())},
                dispatch_tool("questions_game", {}, ctx, decision=d))

    assert play(Cap.LOCAL_ANSWER) == (True, "played")
    assert play(Cap.TIMERS) == (False, "refused: questions_game is not permitted for this turn")


@pytest.mark.parametrize("decision", [_decide("adult", None, guest_hint=True), _decide("child", None)],
                         ids=["guest", "child"])
def test_guest_and_child_home_questions_are_refused_at_dispatch(decision) -> None:
    class Ha:
        def __init__(self) -> None:
            self.asked: list[str] = []

        def converse(self, request):
            self.asked.append(request)
            return {"ok": True, "speech": "ok", "targets": []}

    ha = Ha()
    home = HomeTool(ha)
    home.names = [("Office light", "light"), ("Alex", "person"), ("Porch", "camera")]
    home.screen_names = []
    ctx = type("Ctx", (), {"assistant": type("A", (), {"home": home})(), "outside": TurnOutside()})()
    out = dispatch_tool("home_assistant", {"request": "where is Alex"}, ctx, decision=decision)
    assert out.startswith("refused") and ha.asked == []
    offered = [t for t in offered_tools(decision=decision, home=home) if t.name == "home_assistant"]
    assert decision.allows(Cap.DEVICE_CONTROL) == bool(offered)
    if offered:
        described = offered[0].schema()["function"]["description"]
        assert "Alex" not in described and "Porch" not in described
    control = _decide("adult", None)
    assert dispatch_tool("home_assistant", {"request": "where is Alex"}, ctx, decision=control).startswith("done")


def test_an_adult_lowered_to_teen_gets_no_private_memory_a_teen_does() -> None:
    assert not _decide("adult", "teen").own_private_reader
    assert timer_scope(decision=_decide("adult", "teen")) == ("alex", True), "no sight of the adult's timer labels"
    assert timer_scope(decision=_decide("teen", "teen")) == ("alex", False)
    assert _decide("teen", "teen").own_private_reader and _decide("teen", None).own_private_reader


def test_a_quiet_view_neither_reads_nor_cancels_a_fuller_views_timers(tmp_path: Path) -> None:
    scheduler = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: False)
    scheduler.set_timer("d", 600, "private errand", owner="alex", quiet=False)
    quiet = DeviceTimers(scheduler, "d", "alex", quiet=True)
    assert quiet.remaining() and "errand" not in str(quiet.remaining())
    assert quiet.cancel_all() == 0 and scheduler.pending_ids("d", owner="alex")
    assert DeviceTimers(scheduler, "d", "alex", quiet=False).cancel_all() == 1


@pytest.mark.parametrize("hint", ["teen", "restricted"])
def test_a_speaker_limit_from_a_device_record_is_a_guest_turn(hint: str) -> None:
    decision = decide_turn(ceiling="adult", user="Alex", mode="normal", guest_hint=False, limit=hint)
    assert decision.guest and not decision.allows(Cap.MEMORY_READ)
