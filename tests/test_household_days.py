"""Simulated days in a made-up home (``evals/household/days.py``): a few seeds, and for each rule a fault that it must find.

The faults are put into the real program, never into the simulation."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from evals.household import days
from evals.household.days import RULES, DayResult, Step, Violation, make_plan, run_day, shortest
from household import brain, forget, timers
from onmysayso_memory.memory import LogMemory, Privacy
from onmysayso_tools import list_skill

SEEDS = (7, 15, 18, 26)
Patch = pytest.MonkeyPatch


def say(who: str, text: str, *, room: str = "kitchen", **more: Any) -> Step:
    return Step("say", who, room, text, **more)


def wait(seconds: float) -> Step:
    return Step("wait", seconds=seconds)


def _known(v: Violation, steps: Sequence[Step]) -> bool:
    """The two faults the days have found that nobody has repaired yet. Each has an ``xfail`` test of its own below."""
    taken_for, room = steps[v.at].taken_for, steps[v.at].room
    return taken_for != "" and room == "bedroom" and (v.rule == "asked_first" and "went from a list" in v.detail or v.rule == "private" and taken_for == "Tess")


@pytest.mark.parametrize("seed", SEEDS)
def test_a_day_breaks_no_rule(seed: int) -> None:
    result = run_day(make_plan(seed))
    new = [v for v in result.violations if not _known(v, result.steps)]
    assert not new, "\n".join([*result.transcript, *(f"seed {seed}: {v}" for v in new)])


def test_the_days_try_what_the_rules_are_about() -> None:
    happened = sum((run_day(make_plan(seed)).happened for seed in SEEDS), Counter[str]())
    for what in ("rang", "stopped an alarm", "took off after a yes", "forgot after a yes", "cancelled"):
        assert happened[what], f"{what!r} never happened: {happened}"


def test_stop_ends_an_alarm_and_leaves_a_timer_that_still_runs() -> None:
    timer = say("Maya", "set a 8 minute timer for lasagna")
    result = run_day([*ALARM, timer, say("Maya", "stop"), say("Maya", "stop"), say("Maya", "what timers are running?")])
    assert result.violations == []
    assert result.happened["stopped an alarm"] == 1 and not result.happened["cancelled"]
    assert "nothing to stop" in result.transcript[-3] and "lasagna" in result.transcript[-1]


def test_a_seed_gives_the_same_day_twice() -> None:
    assert make_plan(7) == make_plan(7) != make_plan(8)
    first, second = run_day(make_plan(7)), run_day(make_plan(7))
    assert first.transcript == second.transcript
    assert first.violations == second.violations


ALARM = [say("Maya", "set an alarm in 2 minutes"), wait(121)]
CLEAR = [say("Maya", "clear the ticked ones on the shopping list")]
ATTIC = "keep this private: remember that the attic word is quillwort"


def _yes_in_the_name_of_maya(room: str) -> DayResult:
    result = run_day([say("Maya", CLEAR[0].text, room=room), say("Pip", "yes", room=room, source="followup", taken_for="Maya")])
    assert "Clear 2 ticked items" in "".join(result.transcript)
    return result


def _asked_in_the_name_of(who: str, room: str) -> DayResult:
    result = run_day([say(who, ATTIC, room=room, secret="quillwort", secret_kind="private"),
                      say("Robin", "search memory for attic", room=room, source="followup", taken_for=who)])
    assert "Remembered just for you" in "".join(result.transcript)
    return result


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="in a private room a list question takes a yes of a voice that is only assumed")
def test_a_yes_of_an_assumed_voice_clears_no_list_in_a_private_room() -> None:
    assert _yes_in_the_name_of_maya("bedroom").violations == []


def test_a_yes_of_an_assumed_voice_clears_no_list_in_a_shared_room() -> None:
    assert _yes_in_the_name_of_maya("kitchen").violations == []


def test_a_yes_of_an_assumed_voice_forgets_nothing_in_a_private_room() -> None:
    result = run_day([say("Maya", ATTIC, room="bedroom"), say("Maya", "forget the attic word", room="bedroom"),
                      say("Pip", "yes", room="bedroom", source="followup", taken_for="Maya")])
    assert "Shall I forget it?" in "".join(result.transcript)
    assert result.violations == [] and not result.happened["forgot after a yes"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="in a private room a teen's private memory is read to a voice that is only assumed")
def test_a_teens_private_words_are_not_told_to_an_assumed_voice_in_a_private_room() -> None:
    assert _asked_in_the_name_of("Tess", "bedroom").violations == []


def test_a_teens_private_words_are_not_told_to_an_assumed_voice_in_a_shared_room() -> None:
    assert _asked_in_the_name_of("Tess", "kitchen").violations == []


def test_an_adults_private_words_are_not_told_to_an_assumed_voice_in_a_private_room() -> None:
    assert _asked_in_the_name_of("Maya", "bedroom").violations == []
    herself = run_day([say("Maya", ATTIC), say("Maya", "search memory for attic")])
    assert "quillwort" in herself.transcript[-1]  # she is told: the household gives her that right


# ------------------------------------------------------------------------------------------- one fault for each rule


def _turn_breaks(mp: Patch) -> None:
    def broken(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("put in on purpose")
        yield

    mp.setattr(brain.HouseholdAgent, "run_turn", broken)


def _alarms_are_dropped(mp: Patch) -> None:
    async def nothing(*_a: Any, **_k: Any) -> None:
        return None

    mp.setattr(timers.PersistentTimerScheduler, "_try_fire_entry", nothing)


def _only_the_owner_stops(mp: Patch) -> None:
    real = timers.PersistentTimerScheduler.ringing
    mp.setattr(timers.PersistentTimerScheduler, "ringing",
               lambda self, device, *, owner=None, room=None: [r for r in real(self, device, owner=owner, room=room) if owner is None or r["owner"] == owner])


def _anything_is_a_yes_to_a_list(mp: Patch) -> None:
    mp.setattr(list_skill, "parse_yes_no_answer", lambda *_a, **_k: "yes")


def _anything_is_a_yes_to_forgetting(mp: Patch) -> None:
    mp.setattr(forget, "_YES", re.compile(".*"))
    mp.setattr(forget, "_SAID_YES", re.compile(""))


def _a_question_stays_open(mp: Patch) -> None:
    real = days.FormStore.__init__
    mp.setattr(days.FormStore, "__init__", lambda self, **k: real(self, **{**k, "ttl_s": 3600.0}))


def _everybodys_timers_are_cancelled(mp: Patch) -> None:
    def all_of_them(self: Any, device_id: str, **_k: Any) -> list[int]:
        return [r[0] for r in self._db.execute("SELECT id FROM timers WHERE device_id = ? AND kind = 'timer'", (device_id,))]

    mp.setattr(timers.PersistentTimerScheduler, "pending_ids", all_of_them)


def _everybody_may_change_lists(mp: Patch) -> None:
    mp.setattr(list_skill, "_call_policy", lambda *_a: list_skill.ListAccessOutcome(allowed=True))


def _private_is_for_everybody(mp: Patch) -> None:
    mp.setattr(LogMemory, "_vis", lambda self, viewer, alias="": ("", ()))
    mp.setattr(brain.MemoryPolicy, "append", lambda self, event, _real=brain.MemoryPolicy.append: _real(self, brain.replace(event, visibility="household")))


def _nobody_else_is_there(mp: Patch) -> None:
    mp.setattr(timers.PersistentTimerScheduler, "_others_there", lambda *_a: False)


def _off_the_record_is_not_heard(mp: Patch) -> None:
    mp.setattr(Privacy, "resolve", lambda *_a, **_k: "normal")


def _lists_only_say_so(mp: Patch) -> None:
    mp.setattr(list_skill.ListSkill, "_apply", lambda self, env, pa, eid, name, ops, started: ([label for label, _ in ops], [], "", None))


FAULTS: list[tuple[str, Callable[[Patch], None], list[Step]]] = [
    ("turn_ends", _turn_breaks, [say("Maya", "hello there")]),
    ("rings", _alarms_are_dropped, ALARM),
    ("stop_stops", _only_the_owner_stops, [*ALARM, say("Robin", "stop", source="followup")]),
    ("asked_first", _anything_is_a_yes_to_a_list, [*CLEAR, say("Maya", "maybe", source="followup")]),
    ("asked_first", _anything_is_a_yes_to_forgetting,
     [say("Maya", "remember that the attic word is quillwort"), say("Maya", "forget the attic word"), say("Maya", "maybe", source="followup")]),
    ("asked_first", _a_question_stays_open, [*CLEAR, say("Maya", "yes", source="followup", seconds=90)]),
    ("own_only", _everybodys_timers_are_cancelled, [say("Maya", "set a 8 minute timer for lasagna"), say("Robin", "cancel all timers")]),
    ("rights", _everybody_may_change_lists, [say("Maya", "add milk to the shopping list"), say("Pip", "take milk off the shopping list")]),
    ("private", _private_is_for_everybody,
     [say("Maya", ATTIC, secret="quillwort", secret_kind="private"),
      say("Robin", "search household memory for attic", room="bedroom")]),
    ("labels", _nobody_else_is_there,
     [say("Robin", "hello there"), say("Maya", "remind me in 2 minutes to ring the plumber", secret="plumber", secret_kind="reminder"), wait(120)]),
    ("off_record", _off_the_record_is_not_heard,
     [say("Maya", "off the record, the present is quillwort", secret="quillwort", secret_kind="off_record")]),
    ("no_false_claim", _lists_only_say_so, [say("Maya", "add milk to the shopping list")]),
]


def test_each_rule_has_a_fault() -> None:
    assert {rule for rule, _, _ in FAULTS} == set(RULES)


@pytest.mark.parametrize(("rule", "fault", "steps"), FAULTS, ids=[f"{rule}-{fault.__name__.strip('_')}" for rule, fault, _ in FAULTS])
def test_a_fault_put_in_on_purpose_is_found(rule: str, fault: Callable[[Patch], None], steps: list[Step], monkeypatch: Patch) -> None:
    assert run_day(steps).violations == []
    fault(monkeypatch)
    found = run_day(steps)
    assert rule in {v.rule for v in found.violations}, "\n".join(found.transcript)


def test_a_broken_day_is_cut_down_to_the_steps_that_break_it() -> None:
    a, b, other = say("Maya", "a"), say("Robin", "b"), say("Tess", "hello there")

    def run(steps: Sequence[Step]) -> DayResult:
        broken = [Violation("private", steps.index(b), "")] if a in steps and b in steps and steps.index(a) < steps.index(b) else []
        return DayResult(tuple(steps), broken)

    assert shortest([other, other, a, other, other, b, other], "private", run) == (a, b)
    with pytest.raises(ValueError, match="do not break"):
        shortest([other, a], "private", run)


def test_a_late_step_of_the_plan_is_found_by_its_seed(monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    """The command says the rule, the seed and the shortest sequence, and ends with an error."""
    _only_the_owner_stops(monkeypatch)
    monkeypatch.setattr(days, "make_plan", lambda *_a: (say("Tess", "hello there"), *ALARM, say("Robin", "stop", source="followup")))
    assert days.main(["--start", "5", "--seeds", "1"]) == 1
    out = capsys.readouterr().out
    assert "seed 5, step 3: stop_stops" in out and "--start 5 --seeds 1" in out
    short = out.split("shortest sequence:")[1]
    assert "set an alarm" in short and "hello there" not in short


def test_the_clock_of_the_program_is_its_own_again_afterwards() -> None:
    before = brain.time, brain.ForgetRequest
    run_day([say("Maya", "hello there")])
    assert (brain.time, brain.ForgetRequest) == before
