"""A program that takes longer than a short part of the turn goes on after it: told, stoppable, checked at every step, and silent
when all went well. Over the websocket, with a clock the test moves."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_rig import ALICE, Call, HouseThatKnows, tool_results, voice_call

from household.config import parse_config
from household.programs import STARTED, lowered, _plain_calls
from household.policy import decide_turn
from onmysayso_programs.schema import program_schema
from onmysayso_voice.speakerid.access import Cap

LIGHT = "light.office_spots"


def to(level: str) -> str:
    return f'call("home_assistant", {{request = "set the office lights to {level}%"}})'


DIM = f"{to('5')}\nfor level = 10, 20, 5 do\n  sleep(5)\n  call(\"home_assistant\", {{request = \"set the office lights to \" .. level .. \"%\"}})\nend"
LATER_OFF = 'sleep(300)\ncall("home_assistant", {request = "turn off the office lights"})'
ASK = "Set the office lights to 5%, then add 5% every five seconds up to 20%."


def told_nothing(out: asyncio.Queue[Any]) -> Any:
    """The first message that tells the person something, or None. That a program runs or has ended goes to the device only."""
    while not out.empty():
        msg = out.get_nowait()
        if json.loads(msg.get("text") or "{}").get("type") != "program.state":
            return msg
    return None


class Clock:
    """Program time: it stands still until ``tick``. A sleep ends when it has passed or the program is cancelled."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeping = 0

    def __call__(self) -> float:
        return self.now

    def wait(self, event: threading.Event, seconds: float) -> bool:
        until = self.now + seconds
        self.sleeping += 1
        try:
            while self.now < until:
                if event.wait(0.002):
                    return True
            return event.is_set()
        finally:
            self.sleeping -= 1

    def install(self, brain: Any) -> None:
        brain._program_clock, brain._program_wait_fn = self, self.wait


async def until(what: Callable[[], Any]) -> None:
    for _ in range(1500):
        if what():
            return
        await asyncio.sleep(0.002)
    raise AssertionError("it never happened")


class House:
    """What one test needs: the call, the home, the clock and the brain."""

    def __init__(self, call: Call, ha: HouseThatKnows, llm: Any, clock: Clock, brain: Any) -> None:
        self.call, self.ha, self.llm, self.clock, self.brain = call, ha, llm, clock, brain

    @property
    def level(self) -> int:
        return round(self.ha.devices[LIGHT][2].get("brightness", 0) / 2.55)

    @property
    def jobs(self) -> list[Any]:
        return self.brain._background._jobs

    async def tick(self, seconds: float) -> None:
        """Let time pass; back once every program sleeps again or has ended."""
        await until(lambda: self.clock.sleeping == len(self.jobs))
        asked = len(self.ha.asked)
        self.clock.now += seconds
        await until(lambda: (len(self.ha.asked) > asked and self.clock.sleeping == len(self.jobs)) or not self.jobs)

    async def heard(self, within: float = 3.0) -> dict[str, Any]:
        while True:
            msg = await asyncio.wait_for(self.call._recv(), within)
            if msg.get("type") == "notify":
                return msg

    async def nothing_heard(self) -> None:
        await asyncio.sleep(0.05)
        assert told_nothing(self.call._out) is None


Script = dict[str, Any]  # what is said -> the model's steps, or a function of the tool results


def run(tmp_path: Path, script: Script, case: Callable[[House], Any], *, ha: HouseThatKnows | None = None, programs: dict[str, Any] | None = None,
        then: str = "It is all finished.", **extra: Any) -> None:
    def model(body: Any) -> list[tuple[Any, ...]]:
        said = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
        if tool_results(body):
            return [("call", "no_action", {})] if body.get("tool_choice") else [("text", then)]
        return script.get(said, [("text", "Fine.")])

    async def main() -> None:
        clock, kept = Clock(), []

        def before(brain: Any) -> None:
            kept.append(brain)
            clock.install(brain)
        async with voice_call(tmp_path, model, ha=ha or HouseThatKnows(), programs=programs or {}, before=before, **extra) as (call, home, llm):
            await case(House(call, home, llm, clock, kept[0]))  # type: ignore[arg-type]
        assert not [t for t in threading.enumerate() if t.name.startswith("hh-program")]
    asyncio.run(asyncio.wait_for(main(), 40))


def prog(code: str, **more: Any) -> list[tuple[Any, ...]]:
    return [("call", "run_program", {"code": code, **more})]


# ------------------------------------------------------------------------------------------ 1, 2: quick ones and long ones


def test_a_quick_program_behaves_as_before(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        said = asyncio.create_task(h.call.say("blink"))
        await until(lambda: h.clock.sleeping)
        assert not said.done() and not h.jobs  # it is waited for
        h.clock.now += 3
        assert await said == "Blinked."
        assert h.ha.asked == ["turn off the office lights", "turn on the office lights"]
    code = 'call("home_assistant", {request = "turn off the office lights"})\nsleep(3)\ncall("home_assistant", {request = "turn on the office lights"})'
    run(tmp_path, {"blink": prog(code)}, case, then="Blinked.")


def test_a_long_program_starts_is_told_and_goes_on_while_the_talk_does(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        started = time.monotonic()
        assert await h.call.say(ASK, voice=True) == STARTED  # not the model's "It is all finished."
        assert time.monotonic() - started < 2 and h.level == 5 and h.clock.now == 0
        assert len(h.llm.posts("/chat/completions")) == 1  # nor is it asked: the turn ends at once
        await h.tick(5)
        assert h.level == 10
        assert await h.call.say("how are you", voice=True) == "Fine."
        await h.tick(5)
        assert h.level == 15
        await h.tick(5)
        assert h.level == 20 and not h.jobs
        await h.nothing_heard()  # a normal end is silent
        assert h.brain.program_registry.active_count() == 0
    run(tmp_path, {ASK: prog(DIM)}, case)


def test_something_asked_for_later_happens_later(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("turn the office lights off in five minutes") == STARTED
        await asyncio.sleep(0.02)
        assert h.ha.devices[LIGHT][1] == "on" and h.ha.asked == []
        await h.tick(300)
        assert h.ha.devices[LIGHT][1] == "off"
    run(tmp_path, {"turn the office lights off in five minutes": prog(LATER_OFF)}, case)


def test_a_program_that_starts_late_in_the_turn_is_not_cut_by_its_deadline(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("later") == STARTED  # 1.5 s are half of what is left of the turn
        await h.tick(1.8)
        assert h.ha.asked == ["turn off the office lights"]
    run(tmp_path, {"later": prog(LATER_OFF.replace("300", "1.8"))}, case, turn_deadline_s=3.0)


def test_a_step_that_takes_too_long_does_not_hold_the_turn(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        h.ha.slow = threading.Event()  # type: ignore[attr-defined]
        original = h.ha._converse

        def slow(text: str) -> Any:
            h.ha.slow.wait(5)  # type: ignore[attr-defined]
            return original(text)
        h.ha._converse = slow  # type: ignore[method-assign]
        assert await h.call.say(ASK) == STARTED
        assert h.level == 100
        h.ha.slow.set()  # type: ignore[attr-defined]
        await until(lambda: h.level == 5)
    run(tmp_path, {ASK: prog(DIM)}, case, turn_deadline_s=3.0)  # it leaves when the turn has to end, not before


OFF, ON, KITCHEN, DOOR = (  # the front door is a lock; this home does not know "unlock"
    f'call("home_assistant", {{request = "{r}"}})\n' for r in (
        "turn off the office lights", "turn on the office lights", "turn on the kitchen lights", "turn on the front door"))


def slowed(ha: HouseThatKnows, seconds: float) -> None:
    original = ha._converse

    def slow(text: str) -> Any:
        time.sleep(seconds)
        return original(text)
    ha._converse = slow  # type: ignore[method-assign]


@pytest.mark.parametrize("running", [0, 2])
def test_a_busy_program_asked_for_now_is_not_cut_by_the_foreground_share(tmp_path: Path, running: int) -> None:
    """Neither for the lock at its end, nor because this person has as many running as they may."""
    async def case(h: House) -> None:
        for _ in range(running):
            assert await h.call.say("later") == STARTED
        slowed(h.ha, 0.1)
        assert await h.call.say("the lot") == "All done."
        assert h.ha.asked[-4:] == ["turn off the office lights", "turn on the kitchen lights", "turn on the office lights", "turn on the front door"]
        assert len(h.jobs) == running
    run(tmp_path, {"later": prog(LATER_OFF), "the lot": prog(OFF + KITCHEN + ON + DOOR)}, case, programs={"foreground_s": 0.05}, then="All done.")


def test_a_wait_that_may_not_leave_the_turn_but_fits_in_it_stays(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        said = asyncio.create_task(h.call.say("open for a moment"))
        await until(lambda: h.clock.sleeping)
        h.clock.now += 3
        assert await said == "All done." and h.ha.asked == ["turn on the office lights", "turn on the front door"]
    run(tmp_path, {"open for a moment": prog(f"{ON}sleep(3)\n{DOOR}")}, case, programs={"foreground_s": 1}, then="All done.")


def test_a_program_that_goes_on_cannot_ask_to_forget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[Any] = []
    monkeypatch.setattr("household.forget.ForgetRequest.run", lambda self, args, ctx: ran.append(args) or "x")

    async def case(h: House) -> None:
        assert await h.call.say("tidy up") == STARTED
        await h.tick(300)
        await until(lambda: not h.jobs)
    run(tmp_path, {"tidy up": prog('sleep(300)\ncall("forget", {what = "pasta"})')}, case)
    assert ran == []


def test_a_lock_moved_within_the_turn_does_not_keep_the_rest_from_going_on(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("let me in") == STARTED and h.ha.asked == ["turn on the front door"]
        await h.tick(300)
        assert h.ha.asked[-1] == "turn off the office lights"
        await h.nothing_heard()
    run(tmp_path, {"let me in": prog(DOOR + LATER_OFF)}, case)


def test_what_else_was_done_or_asked_in_the_turn_is_not_lost(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("timer too") == f"The timer is set. {STARTED}"
        assert await h.call.say("stop") == "Okay, I stopped that. Your timer is still running."
        assert await h.call.say("time too") == f"{STARTED} It is noon."
        note = tool_results(h.llm.posts("/chat/completions")[-1])[-1]
        assert "not finished" in note
    run(tmp_path, {"timer too": [("call", "set_timer", {"seconds": 600}), *prog(LATER_OFF)],
                   "time too": [("call", "get_time", {}), *prog(LATER_OFF)]}, case, then="It is noon.")


def test_what_failed_beside_it_is_told_and_so_is_the_start(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        h.ha.fail["conversation"] = (500, "boom")
        assert await h.call.say("both") == ("Sorry, one of those didn't work. "
                                            "The rest has started, and you can say stop to end it.")
        assert len(h.jobs) == 1
    run(tmp_path, {"both": [("call", "home_assistant", {"request": "turn on the kitchen lights"}), *prog(LATER_OFF)]}, case)


def rest_of_the_turn(tmp_path: Path, how: str, case: Callable[[House, Callable[[], Any]], Any], *, first: tuple[Any, ...] = ("call", "get_time", {})) -> None:
    """The program has started and the model has to answer something else too: it is "slow" with that, or there is an "error"."""
    gate = threading.Event()

    class Slow(list):
        def __iter__(self) -> Any:
            gate.wait(5)
            return super().__iter__()

    def model(body: Any) -> Any:
        if not tool_results(body):
            return [first, *prog(LATER_OFF)]
        if how == "error":
            raise RuntimeError("the model is down")
        return Slow([("text", "noon")])

    async def main() -> None:
        clock, kept = Clock(), []
        async with voice_call(tmp_path, model, ha=HouseThatKnows(), programs={}, turn_deadline_s=8.0 if how == "error" else 2.5,
                              gateway={"demote_hard_below": 0.1}, before=lambda b: (kept.append(b), clock.install(b))) as (call, ha, llm):
            await call._send({"type": "turn.start", "turn_id": "x", "input": "text", "text": "time too", "speaker": {"account": ALICE}})

            async def done() -> tuple[str, str]:
                said = ""
                while True:
                    msg = await call._recv()
                    said += msg.get("delta", "")
                    if msg.get("type") == "reply.done":
                        gate.set()
                        return said, msg["reason"]
            await case(House(call, ha, llm, clock, kept[0]), done)  # type: ignore[arg-type]
            gate.set()
    asyncio.run(asyncio.wait_for(main(), 20))


@pytest.mark.parametrize("how", ["error", "slow"])
def test_what_was_said_to_have_started_goes_on_when_the_rest_of_the_turn_fails(tmp_path: Path, how: str) -> None:
    async def case(h: House, done: Callable[[], Any]) -> None:
        said, reason = await done()
        assert STARTED in said and reason != "complete" and len(h.jobs) == 1
        await h.tick(300)
        assert h.ha.asked == ["turn off the office lights"]
        await h.nothing_heard()
    rest_of_the_turn(tmp_path, how, case)


def test_a_turn_that_is_interrupted_takes_its_program_with_it_and_tells(tmp_path: Path) -> None:
    async def case(h: House, done: Callable[[], Any]) -> None:
        said = ""
        while STARTED not in said:
            said += (await h.call._recv()).get("delta", "")
        await h.call._send({"type": "turn.cancel", "turn_id": "x"})
        await until(lambda: not h.jobs)
        assert (await h.heard())["text"].endswith(": the answer in which I started it was interrupted.")
        assert h.ha.asked == []
        await h.nothing_heard()
    rest_of_the_turn(tmp_path, "slow", case)


def test_a_speaker_withdrawn_in_the_same_turn_ends_it_and_is_told_later(tmp_path: Path) -> None:
    async def case(h: House, done: Callable[[], Any]) -> None:
        said = ""
        while STARTED not in said:
            said += (await h.call._recv()).get("delta", "")
        await h.call._send({"type": "speaker.check", "turn_id": "x", "account": ALICE, "score": 0.0, "mixed": False})
        await until(lambda: not h.jobs)
        await h.call._send({"type": "speaker.identify", "account": ALICE, "score": 0.9, "method": "voice"})
        assert (await h.heard())["text"].endswith("I can't tell any more that it was you who asked.")
        assert h.ha.asked == []
    rest_of_the_turn(tmp_path, "slow", case)


def test_what_nobody_was_told_of_ends_with_a_turn_that_fails(tmp_path: Path) -> None:
    """Something beside it failed, so its start is only told at the end of the turn, which never came."""
    async def case(h: House, done: Callable[[], Any]) -> None:
        said, reason = await done()
        assert "tarted" not in said and reason != "complete"
        await until(lambda: not h.jobs)
        await h.nothing_heard()
    rest_of_the_turn(tmp_path, "slow", case, first=("call", "no_such_tool", {}))


# ------------------------------------------------------------------------------------------ 3: stop


@pytest.mark.parametrize("words", ["stop", "Stop.", "Please stop it now", "cancel that", "Librarian, stop"])
def test_stop_ends_it_says_so_and_leaves_things_as_they_are(tmp_path: Path, words: str) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        await h.tick(5)
        asked = len(h.llm.seen)
        assert await h.call.say(words) == "Okay, I stopped that." and len(h.llm.seen) == asked
        await until(lambda: not h.jobs)
        h.clock.now += 100
        await h.nothing_heard()
        assert h.level == 10
    run(tmp_path, {ASK: prog(DIM)}, case)


@pytest.mark.parametrize("words", ["stop the timer", "stop the music", "stop the lights", "cancel the office lights", "stop everything", "stop and turn the lights off at nine", "don't stop", "when does it stop"])
def test_a_stop_about_something_else_is_left_to_the_model(tmp_path: Path, words: str) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        await h.call.say(words)
        assert len(h.jobs) == 1 and h.llm.posts("/chat/completions")[-1]["messages"][-1]["role"] in ("user", "system")
    run(tmp_path, {ASK: prog(DIM)}, case)


def test_the_model_can_stop_it_too_and_is_told_how(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        def offered() -> dict[str, Any]:
            body = [b for b in h.llm.posts("/chat/completions") if b.get("tools")][-1]
            return next(t["function"] for t in body["tools"] if t["function"]["name"] == "run_program")["parameters"]
        await h.call.say(ASK)
        assert "stop" not in offered()["properties"] and offered()["required"] == ["code"]
        assert await h.call.say("that will do with the dimming") == "I ended it."
        assert "stop" in offered()["properties"] and h.level == 5
        await until(lambda: not h.jobs)
    run(tmp_path, {ASK: prog(DIM), "that will do with the dimming": [("call", "run_program", {"stop": True})]}, case, then="I ended it.")


def test_a_new_program_can_take_the_place_of_the_old_one(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        assert await h.call.say("rather off in five minutes") == STARTED
        await until(lambda: len(h.jobs) == 1)
        await h.tick(300)
        assert h.ha.asked == ["set the office lights to 5%", "turn off the office lights"]
    run(tmp_path, {ASK: prog(DIM), "rather off in five minutes": prog(LATER_OFF, stop=True)}, case, programs={"background_per_person": 1})


def test_with_a_timer_a_bare_cancel_is_not_guessed(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say("both")
        assert await h.call.say("cancel that") == "Fine." and len(h.jobs) == 1
        assert await h.call.say("stop") == "Okay, I stopped that. Your timer is still running."
        assert h.brain.timers._db.execute("SELECT COUNT(*) FROM timers WHERE fired = 0").fetchone() == (1,)
    run(tmp_path, {"both": [("call", "set_timer", {"seconds": 600}), *prog(LATER_OFF)]}, case)


def test_a_game_being_played_gets_the_stop_first(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        await h.call.say("Would you like to play a game of questions?")
        assert await h.call.say("stop") == "Paused." and len(h.jobs) == 1
        assert await h.call.say("stop") == "Okay, I stopped that."  # the game has stopped already
        assert "aused" in await h.call.say("stop")  # nothing runs: as it always was
    run(tmp_path, {ASK: prog(DIM)}, case)


def test_the_learning_mode_gets_the_stop_first(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        await h.call.say("start learning mode")
        assert await h.call.say("stop") == "Socratic dialogue is off." and len(h.jobs) == 1
        assert await h.call.say("stop") == "Okay, I stopped that."
    run(tmp_path, {ASK: prog(DIM)}, case)


@pytest.mark.parametrize("hint", ["guest", "private", "off_the_record", "restricted", "teen"])
def test_whoever_is_on_the_call_may_stop_it_with_fewer_rights_too(tmp_path: Path, hint: str) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        assert (await h.call.say("stop", hint)).endswith("Okay, I stopped that.")
        await until(lambda: not h.jobs)
    run(tmp_path, {ASK: prog(DIM)}, case)


# ------------------------------------------------------------------------------------------ 4: a failure is told


def test_a_step_that_fails_ends_it_and_is_told_once(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        h.ha.fail["conversation"] = (500, "boom")
        h.clock.now += 5
        msg = await h.heard()
        assert msg["kind"] == "announcement"
        assert msg["text"] == "I stopped something I was doing for you before it was finished: that didn't work for the office lights."
        h.ha.fail.clear()
        h.clock.now += 100
        await h.nothing_heard()
        assert h.level == 5 and not h.jobs
    run(tmp_path, {ASK: prog(DIM)}, case)


def test_it_is_told_after_the_reply_that_is_being_given(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        conn = h.brain.timers._conns["gw"][0]
        conn.reply_turn = "busy"  # a reply is on its way
        h.ha.fail["conversation"] = (500, "boom")
        h.clock.now += 5
        await until(lambda: not h.jobs)
        await h.nothing_heard()
        conn.reply_turn = None
        await h.brain.on_turn_done(conn.device, conn)
        assert "before it was finished" in (await h.heard())["text"]
    run(tmp_path, {ASK: prog(DIM)}, case)


@pytest.mark.parametrize(("code", "why"), [
    ("sleep(5)\nerror('boom')", "something in it didn't work"),
    ("while true do sleep(50) end", "I can only keep something going for 10 minutes"),
    (f"for i = 1, 9 do sleep(5) {to('7')} end", "it took more steps than I may do")])
def test_a_program_that_cannot_finish_is_told(tmp_path: Path, code: str, why: str) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("go") == STARTED
        for _ in range(12):
            if h.jobs:
                await until(lambda: h.clock.sleeping or not h.jobs)
                h.clock.now += 50
                await asyncio.sleep(0.02)
        assert (await h.heard())["text"].endswith(f": {why}.")
    run(tmp_path, {"go": prog(code)}, case, programs={"max_tool_calls": 3})


def test_a_program_that_failed_in_the_turn_does_not_go_on(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        h.ha.fail["conversation"] = (500, "boom")
        said = await h.call.say(ASK)
        assert said.startswith("Sorry, that didn't work for the office lights.") and STARTED not in said and not h.jobs
    run(tmp_path, {ASK: prog(DIM)}, case)


def test_a_wait_that_is_too_long_is_refused_at_once(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        said = await h.call.say("in an hour")
        assert said == "Sorry, I can only keep something going for 10 minutes. Shall I do it now?" and not h.jobs
    run(tmp_path, {"in an hour": prog(LATER_OFF.replace("300", "3600"))}, case, then="Shall I do it now?")


# ------------------------------------------------------------------------------------------ an answer that comes later

LOOK = 'local a = call("get_time", {})\nsleep(60)\nprint("It was " .. a .. " and now\\nit is later.")'


def test_what_only_looked_something_up_tells_what_it_printed(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("check twice") == STARTED
        h.clock.now += 60
        msg = await h.heard()
        assert msg["kind"] == "announcement" and msg["text"].startswith("It was ") and msg["text"].endswith(" and now it is later.")
        await h.nothing_heard()
    run(tmp_path, {"check twice": prog(LOOK)}, case)


def test_the_answer_to_a_short_look_is_waited_for(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        said = asyncio.create_task(h.call.say("check twice"))
        await until(lambda: h.clock.sleeping)
        h.clock.now += 5
        assert await said == "It is later." and not h.jobs
    run(tmp_path, {"check twice": prog(LOOK.replace("60", "5"))}, case, then="It is later.")


@pytest.mark.parametrize("end", ["print('Dimmed.')", ""])
def test_what_changed_something_or_printed_nothing_ends_in_silence(tmp_path: Path, end: str) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("go") == STARTED
        h.clock.now += 60
        await until(lambda: not h.jobs)
        await h.nothing_heard()
    run(tmp_path, {"go": prog(f"{OFF if end else ''}sleep(60)\n{end}")}, case)


def test_what_memory_said_is_not_told_unasked(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("check") == STARTED
        h.clock.now += 60
        text = (await h.heard())["text"]
        assert "may be private" in text and "SECRET" not in text
    run(tmp_path, {"check": prog('call("memory_search", {query = "x"})\nsleep(60)\nprint("SECRET")')}, case)


def test_what_may_be_told_later(tmp_path: Path) -> None:
    from dataclasses import replace

    from household.programs import CoreHostTools

    def told(asked: Any, now: Any, text: str = "It is SECRET.") -> str:
        ctx: Any = None
        return CoreHostTools(ctx, decision=asked, home=object(), decide=lambda: now).may_tell(text)  # type: ignore[arg-type]
    adult, teen = (decide_turn(ceiling=c, user="Alice", mode="normal", guest_hint=False) for c in ("adult", "teen"))
    assert told(adult, adult) == "It is SECRET."
    assert "private" in (hidden := told(replace(adult, context_private=True), adult)) and "SECRET" not in hidden
    for now in (None, teen):  # nobody sure any more, or fewer rights than when it was looked up
        assert "SECRET" not in told(adult, now)
    assert len(told(adult, adult, "word " * 500)) < 420


# ------------------------------------------------------------------------------------------ 5: what is running


def test_the_model_knows_what_is_running(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        def prompt() -> str:
            return h.llm.posts("/chat/completions")[-1]["messages"][0]["content"]
        await h.call.say(ASK)
        assert "in the background right now: none." in prompt()
        await h.tick(5)
        await h.call.say("what is running")
        assert f'one started 5 seconds ago when the user said "{ASK}"' in prompt()
        await h.call.say("stop")
        await h.call.say("what is running")
        assert "in the background right now: none." in prompt()
    run(tmp_path, {ASK: prog(DIM)}, case)


# ------------------------------------------------------------------------------------------ safety


def test_a_demoted_speaker_does_not_go_on_acting(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        await h.call._send({"type": "speaker.check", "turn_id": "t1", "account": ALICE, "score": 0.0, "mixed": False})
        assert (await h.call._recv())["reason"] == "demoted"
        h.clock.now += 5
        await until(lambda: not h.jobs)
        assert h.level == 5
        await h.nothing_heard()  # not to a voice that may be somebody else
        await h.call._send({"type": "speaker.identify", "account": ALICE, "score": 0.9, "method": "voice"})
        assert (await h.heard())["text"].endswith("I can't tell any more that it was you who asked.")
    run(tmp_path, {ASK: prog(DIM)}, case, gateway={"demote_hard_below": 0.1})


def test_a_demotion_on_another_connection_counts(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        h.brain._demotions.demote("gw", ALICE)
        h.clock.now += 5
        await until(lambda: not h.jobs)
        assert h.level == 5
    run(tmp_path, {ASK: prog(DIM)}, case)


def test_a_guest_has_none_and_a_private_turn_neither(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        for hint in ("guest", "private", "off_the_record", "restricted"):
            assert STARTED not in await h.call.say("later", hint)
            assert not h.jobs, hint
        h.clock.now += 1000
        await asyncio.sleep(0.02)
        assert h.ha.asked == []
    run(tmp_path, {"later": prog(LATER_OFF)}, case)


@pytest.mark.parametrize("request_", ["unlock the front door", "close the sunroom shade"])
def test_no_lock_or_cover_later_than_the_turn_also_for_who_may_use_them(tmp_path: Path, request_: str) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("later") == "Sorry, I only move locks and covers right when you ask, not later."
        assert not h.jobs and h.ha.asked == []
        # Dynamically constructed tool name ("home_" .. "assistant") is also refused upfront.
        assert await h.call.say("dyn_tool") == "Sorry, I only move locks and covers right when you ask, not later."
        assert not h.jobs and h.ha.asked == []
        assert await h.call.say("in_a_variable") == "Sorry, I only move locks and covers right when you ask, not later."
        assert not h.jobs and h.ha.asked == []
        assert await h.call.say("hidden") == STARTED  # split request: refused at runtime by _call_later
        await h.tick(60)
        assert (await h.heard())["text"].endswith(": I only move locks and covers right when you ask, not later.")
        assert h.ha.asked == []
        await h.call.say("now")
        assert h.ha.asked[-1].lower() == request_  # within the turn it is allowed
    first, rest = request_.split(" ", 1)
    call = f'call("home_assistant", {{request = "{request_}"}})'
    words = " .. ' ' .. ".join(f'"{w}"' for w in [first, *rest.split()])
    run(
        tmp_path,
        {
            "later": prog(f"sleep(60)\n{call}"),
            "dyn_tool": prog(f'sleep(60)\ncall("home_" .. "assistant", {{request = "{request_}"}})'),
            "now": prog(call),
            "in_a_variable": prog(f'local r = "{request_}"\nsleep(60)\ncall("home_assistant", {{request = r}})'),
            "hidden": prog(f'sleep(60)\ncall("home_assistant", {{request = {words}}})'),
        },
        case,
    )


def test_lock_guard_does_not_fire_on_harmless_text_without_home_tool(tmp_path: Path) -> None:
    # Include a cover entity naming "Window" so "window" triggers HomeTool.about_locks(),
    # AND test LOCK_WORDS ("open", "door", "close", "curtains") in print() text both alone and alongside a light call.
    ha = HouseThatKnows()
    ha.devices["cover.window_shade"] = ["Living Room Window Shade", "open", {}]

    async def case(h: House) -> None:
        assert await h.call.say("haiku_window") == STARTED
        await h.tick(15)
        assert "Snow on the window" in (await h.heard())["text"]
        assert h.ha.asked == []

        assert await h.call.say("haiku_door") == STARTED
        await h.tick(15)
        assert "Open the door" in (await h.heard())["text"]
        assert h.ha.asked == []

        # Mixing a harmless home_assistant light call with lock-word print() text must also not false-trigger.
        # Programs that changed something end in silence, so verify it started, finished cleanly, and ran the light call.
        assert await h.call.say("light_and_print") == STARTED
        await h.tick(15)
        await h.nothing_heard()
        assert not h.jobs
        assert h.ha.asked == ["turn off the office lights"]

    run(
        tmp_path,
        {
            "haiku_window": prog('sleep(15)\nprint("Snow on the window, winter keeps its watch")'),
            "haiku_door": prog('sleep(15)\nprint("Open the door and shut the curtains softly")'),
            "light_and_print": prog(
                'call("home_assistant", {request = "turn off the office lights"})\n'
                'sleep(15)\nprint("Close your eyes and rest")'
            ),
        },
        case,
        ha=ha,
    )


def test_only_a_few_at_once(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("later") == STARTED and await h.call.say("later") == STARTED
        assert await h.call.say("later") == "Sorry, I'm already doing as much for you as I can at once, and you can say stop to end it."
        assert len(h.jobs) == 2
        await h.call.say("stop")
        await until(lambda: not h.jobs)
        assert await h.call.say("later") == STARTED
    run(tmp_path, {"later": prog(LATER_OFF)}, case)


def test_a_timer_set_by_a_later_step_really_rings(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert await h.call.say("remind me after that") == STARTED
        assert h.brain.timers._db.execute("SELECT COUNT(*) FROM timers").fetchone() == (0,)
        h.clock.now += 60
        await until(lambda: not h.jobs)
        assert "timer is done" in (await h.heard())["text"]
    run(tmp_path, {"remind me after that": prog('sleep(60)\ncall("set_timer", {seconds = 1, label = "tea"})')}, case, time_scale=0.01)


def test_hanging_up_ends_it_and_the_next_call_hears_so(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        await h.call.close()
        await until(lambda: not h.jobs)
        h.clock.now += 100
        assert h.level == 5
        h.call = again = Call(h.call._app)
        await again.open()
        assert (await h.heard())["text"].endswith("before it was finished: we were disconnected.")
        await again.close()
    run(tmp_path, {ASK: prog(DIM)}, case)


@pytest.mark.parametrize("mode", ["ws_only", "ws_then_ha", "ha_only"])
@pytest.mark.parametrize("why", ["hang up", "demoted", "busy", "answer"])
def test_a_notice_is_never_for_the_house_speaker(tmp_path: Path, mode: str, why: str) -> None:
    async def case(h: House) -> None:
        aloud: list[str] = []
        h.brain.timers._announcer = lambda text: aloud.append(text) or True
        conn = h.brain.timers._conns["gw"][0]
        await h.call.say("check twice" if why == "answer" else ASK)
        if why == "hang up":
            await h.call.close()
        elif why == "demoted":
            h.brain._demotions.demote("gw", ALICE)
        else:
            conn.reply_turn = "busy"
            h.ha.fail["conversation"] = (500, "boom")
        h.clock.now += 60
        await until(lambda: not h.jobs)
        await until(lambda: h.brain.timers._notices)
        await asyncio.sleep(0.05)
        assert aloud == [] and told_nothing(h.call._out) is None and len(h.brain.timers._notices) == 1  # it is kept
        if why == "hang up":
            h.call = again = Call(h.call._app)
            await again.open()
        elif why == "demoted":
            await h.call._send({"type": "speaker.identify", "account": ALICE, "score": 0.9, "method": "voice"})
        else:
            conn.reply_turn = None
            await h.brain.on_turn_done(conn.device, conn)
        assert (await h.heard())["text"] and aloud == []
        if why == "hang up":
            await h.call.close()
    run(tmp_path, {ASK: prog(DIM), "check twice": prog(LOOK)}, case, announce={"mode": mode, "media_player": "media_player.house", "tts_engine": "tts.fake"})


def test_the_core_stops_cleanly_with_one_running(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        await h.call.say(ASK)
        assert h.jobs
        started = time.monotonic()
        await asyncio.to_thread(h.brain._background.shutdown)
        assert time.monotonic() - started < 1 and not h.jobs and h.level == 5
        await h.nothing_heard()
    run(tmp_path, {ASK: prog(DIM)}, case)


def test_words_of_a_private_talk_are_not_repeated(tmp_path: Path) -> None:
    from household.programs import BackgroundPrograms, GoesOn, TurnPrograms, _Job
    from onmysayso_programs.registry import ActiveProgramRegistry
    from onmysayso_programs.types import ProgramLimits

    def note(asked: str, *, owner: str = "alice", words: bool = True) -> str:
        programs = BackgroundPrograms(limits=ProgramLimits(), per_person=2, tell=lambda *a: None, clock=lambda: 0.0)
        programs.admit(_Job(owner=owner, session="s", device="d", asked=asked, zone=None))
        turn = TurnPrograms(ProgramLimits(), registry=ActiveProgramRegistry(), key="k")
        turn.may_stop = lambda: programs.of("alice", "s")
        turn.goes_on = GoesOn(programs, "alice", "s", "d", "", lambda: None, lambda: None)
        return turn.note(words=words, zone=None)
    assert '"dim it"' in note("dim it")
    for hidden in (note(""), note("dim it", words=False), note("dim it", owner="bob")):
        assert "one started" in hidden and "dim it" not in hidden


def test_background_programs_on_change_fires_outside_lock_on_admit_and_drop() -> None:
    from household.programs import BackgroundPrograms, _Job
    from onmysayso_programs.types import ProgramLimits

    events: list[str] = []
    programs: BackgroundPrograms

    def on_change(job: _Job) -> None:
        # Must not hold _lock when invoked (re-entering of() would deadlock if held).
        events.append(f"{job.owner}:{len(programs.of(job.owner, job.session))}")

    programs = BackgroundPrograms(limits=ProgramLimits(), per_person=1, tell=lambda *a: None,
                                  clock=lambda: 0.0, on_change=on_change)
    j1 = _Job(owner="alice", session="s1", device="d", asked="", zone=None)
    j2 = _Job(owner="alice", session="s1", device="d", asked="", zone=None)
    assert programs.admit(j1) is True
    assert programs.admit(j2) is False  # refused: must not emit
    programs.drop(j2)  # unknown: must not emit
    programs.drop(j1)
    assert events == ["alice:1", "alice:0"]


def test_brain_pushes_program_state_only_to_owner_and_recomputes_on_event_loop(tmp_path: Path) -> None:
    import hashlib
    from household.brain import HouseholdBrain, _DialogKey
    from household.programs import BackgroundPrograms, _Job
    from onmysayso_programs.types import ProgramLimits
    from onmysayso_protocol import messages as m

    class FakeConn:
        busy = False

        def __init__(self) -> None:
            self.sent: list[Any] = []

        async def send_msg(self, msg: Any) -> None:
            self.sent.append(msg)

        async def send_stoppable(self, running: bool, here: bool) -> None:
            assert here is False
            await self.send_msg(m.ProgramState(running=running))

    cfg = parse_config({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [{"device_id": "sat-1", "token_sha256": hashlib.sha256(b"tok").hexdigest(), "ceiling": "household"}],
        "llm": {"url": "http://127.0.0.1:1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:1", "dry_run": True},
    })
    brain = HouseholdBrain(cfg)
    brain._background = BackgroundPrograms(limits=ProgramLimits(), per_person=2, tell=lambda *a: None,
                                           on_change=brain._notify_stoppable)
    dev = cfg.web_devices()["sat-1"]
    alex_conn, other_conn, smoke_conn = FakeConn(), FakeConn(), FakeConn()

    async def main() -> None:
        brain._loop = asyncio.get_running_loop()
        s_alex = brain._conn_state(dev, alex_conn)
        s_alex.delivery_owner = "alex"
        s_other = brain._conn_state(dev, other_conn)
        s_other.delivery_owner = "kid"
        s_smoke = brain._conn_state(dev, smoke_conn)
        s_smoke.delivery_owner = "alex"
        s_smoke.smoke = True

        async def drain() -> None:
            await asyncio.sleep(0)
            if brain._push_tasks:
                await asyncio.gather(*list(brain._push_tasks))

        job = _Job(owner="alex", session=s_alex.session_id, device=dev.device_id, asked="", zone=None)
        assert brain._background.admit(job) is True
        await drain()
        assert alex_conn.sent == [m.ProgramState(True)]
        assert other_conn.sent == []
        assert smoke_conn.sent == []

        # Drop before event loop drains queued admit notification: recomputed state must be False.
        alex_conn.sent.clear()
        assert brain._background.admit(_Job(owner="alex", session=s_alex.session_id, device=dev.device_id, asked="", zone=None))
        job2 = brain._background._jobs[-1]
        brain._background.drop(job)
        brain._background.drop(job2)
        await drain()
        assert all(msg == m.ProgramState(False) for msg in alex_conn.sent) and alex_conn.sent
        assert other_conn.sent == [] and smoke_conn.sent == []

        # Active Socratic learning mode keeps program.state True even after background job drops.
        alex_conn.sent.clear()
        s_alex.learning_slots.add(_DialogKey(slot=None))
        job3 = _Job(owner="alex", session=s_alex.session_id, device=dev.device_id, asked="", zone=None)
        assert brain._background.admit(job3)
        brain._background.drop(job3)
        await drain()
        assert alex_conn.sent[-1] == m.ProgramState(True)

    asyncio.run(main())


def test_words_of_one_memory_zone_are_not_told_in_another(tmp_path: Path) -> None:
    people, zones = tmp_path / "people.toml", tmp_path / "zones.toml"
    people.write_text(f'[people.alice]\nprofile = "adult"\nmatrix = ["{ALICE}"]\n\n[privacy]\nstore_guests = false\nstore_children = true\n')
    zones.write_text('default_zone = "home"\n' + "".join(
        f'[zones.{name}]\nengine = "log"\nreaders = ["alice"]\ncross_zone_read = []\nallow_person_private = false\n'
        f'[zones.{name}.location]\nkind = "local"\npath = "{tmp_path}/{name}.db"\n' for name in ("home", "work"))
        + '[[rules]]\nzone = "work"\nphrase = ["work mode"]\nexit_phrase = ["exit work mode"]\nttl_minutes = 60\n')
    asked = "in five minutes turn off the office lights for the budget meeting"

    def model(body: dict[str, Any]) -> list[Any]:
        said = [msg["content"] for msg in body["messages"] if msg["role"] == "user"][-1]
        return [("call", "run_program", {"code": LATER_OFF})] if said == asked and not tool_results(body) else [("text", "Fine.")]

    async def main() -> None:
        memory = {"zones_path": str(zones), "people_path": str(people)}
        async with voice_call(tmp_path, model, ha=HouseThatKnows(), programs={}, memory=memory) as (call, _, llm):
            def prompt() -> str:
                return llm.posts("/chat/completions")[-1]["messages"][0]["content"]

            await call.say("work mode")
            assert STARTED in await call.say(asked)
            await call.say("hello again")
            assert "budget" in prompt()
            await call.say("exit work mode")
            await call.say("hello again")
            assert "budget" not in prompt() and "one started" in prompt()

    asyncio.run(asyncio.wait_for(main(), 40))


def test_a_later_step_has_no_more_rights_than_the_turn_or_now(tmp_path: Path) -> None:
    def adult(**kw: Any) -> Any:
        return decide_turn(**{"ceiling": "adult", "user": "Alice", "mode": "normal", "guest_hint": False, **kw})
    full = lowered(adult(), adult())
    assert full is not None and full.allows(Cap.DEVICE_CONTROL) and not full.allows(Cap.LOCKS)
    teen = decide_turn(ceiling="teen", user="Alice", mode="normal", guest_hint=False)
    for asked, now in ((adult(), teen), (teen, adult())):
        less = lowered(asked, now)
        assert less is not None and not less.allows(Cap.READ_PRIVATE_MEMORY)
    assert lowered(adult(), None) is lowered(adult(), adult(guest_hint=True)) is lowered(adult(), adult(user="Bob")) is None


# ------------------------------------------------------------------------------------------ settings and words


def test_the_settings_and_their_checks(tmp_path: Path) -> None:
    def cfg(**programs: Any) -> Any:
        return parse_config({"version": 1, "state_dir": str(tmp_path), "devices": [], "llm": {"url": "http://127.0.0.1:1/v1", "model": "x"},
                             "ha": {"url": "http://127.0.0.1:1", "dry_run": True}, "programs": programs}, environ={}).programs
    assert (cfg().foreground_s, cfg().background_s, cfg().background_per_person) == (4.0, 600.0, 2)
    assert cfg().background_limits().max_sleep_s == 600.0 and cfg(background_s=0).background_limits() is None
    short = cfg(background_s=1, max_runtime_s=3).background_limits()
    assert (short.max_runtime_s, short.max_sleep_s) == (1, 1)
    for bad in ({"foreground_s": 0}, {"background_s": -1}, {"background_s": True}, {"background_per_person": 0}, {"background_s": "long"}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            cfg(**bad)


def test_programs_can_be_kept_inside_the_turn(tmp_path: Path) -> None:
    async def case(h: House) -> None:
        assert STARTED not in await h.call.say("later")
        body = json.dumps(h.llm.posts("/chat/completions")[0])
        assert "background" not in body
        assert h.brain._background is None
    run(tmp_path, {"later": prog(LATER_OFF)}, case, programs={"background_s": 0})


def test_the_tools_say_which_one_acts_later() -> None:
    plain, later = (json.dumps(program_schema(600, 50, max_sleep_s=600, goes_on=on)) for on in (False, True))
    assert "it only announces" in later and "it only announces" not in plain and "600s each" in later
    from onmysayso_tools.tools import BY_NAME
    assert "cannot switch or change anything" in BY_NAME["set_timer"].description


@pytest.mark.parametrize("code", [
    'local r = "lock the front door"\ncall("home_assistant", {request = r})',
    'local a = {request = "lock the front door"}\ncall("home_assistant", a)',
    'local c = call\nc("home_assistant", {request = "lock the front door"})',
    'for _, r in ipairs({"lock the front door"}) do call("home_assistant", {request = r}) end',
])
def test_a_call_that_cannot_be_read_is_judged_by_every_text_in_the_program(code: str) -> None:
    assert not _plain_calls(code)


def test_written_out_calls_are_read_as_they_stand() -> None:
    assert _plain_calls('-- call the kids\ncall("home_assistant", {request = "lights off (all)"})\nsleep(5)\nprint("call me")')
