"""Forgetting asks first: through the real core, with a scripted model that would do anything at once."""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import call_rig as rig
from household.forget import ANSWER_S, MOST, Asked, ForgetRequest, closest, repeats
from onmysayso_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from onmysayso_tools.outcome import Changed, Failed, Looked, Untried
from onmysayso_tools.tools import ToolContext

SOUP, STEW, CAR = "The pasta recipe with lemon is my favorite.", "My aunt's stew recipe needs thyme.", "The car is parked on Elm Street."
ASK = "Forget what I said about the pasta recipe."


def talk(tmp_path: Path, *said: Any, reply: str | None = "I'll look.", what: str | list[str] = "the pasta recipe", hints: dict[str, str] | None = None, who: str = "Alice",
         also: tuple[str, dict[str, Any]] | None = None, prompts: list[str] | None = None, may_fail: bool = False, more: list[str] | None = None, frames: list[Any] | None = None, how: dict[str, str] | None = None, **extra: Any) -> tuple[list[str], set[str]]:
    """What the assistant answers, and which of the facts are still found afterwards."""
    answers: list[str] = []
    left: set[str] = set()

    calls = [("call", "forget", {"what": w}) for w in ([what] if isinstance(what, str) else what)] + ([("call", *also)] if also else [])

    def model(body: Any) -> rig.Step | tuple[int, str]:
        if prompts is not None:
            prompts.append(str(body["messages"]))
        if (done := len(rig.tool_results(body))) and done < len(calls):
            return [calls[done]]
        if done:
            return [("text", reply)] if reply is not None else (500, "boom")
        if re.search(r"\b(?:forget|get rid)\b", body["messages"][-1]["content"], re.I) and "about" in body["messages"][-1]["content"]:
            return [calls[0]]
        return [("text", "I see.")]

    async def go() -> None:
        def seed(brain: Any) -> None:
            for text in (SOUP, STEW, CAR, *(more or ())):
                brain._memory_policy.append(Event(session_id="old", said_by="Alice", kind="remember", text=text))
            left.add("seeded")
            seed.brain = brain  # type: ignore[attr-defined]

        async with rig.voice_call(tmp_path, model, before=seed, **extra) as (call, _, _):
            for text in said:
                try:
                    raw_how = (how or {}).get(text, "")
                    parts = raw_how.split()
                    kw: dict[str, Any] = dict(zip(("how", "nearest"), parts[:2], strict=False))
                    if len(parts) > 2:
                        kw["alike"] = parts[2] == "alike"
                    answers.append(await call.say(text, (hints or {}).get(text), voice=True, **kw))
                except Exception:
                    if not may_fail:
                        raise
                if frames is not None:
                    frames.extend(e for _, e in call.events)  # of this turn
            policy = seed.brain._memory_policy  # type: ignore[attr-defined]
            policy.flush()
            left.clear()
            left.update(e.text for e in policy.search("pasta recipe stew car Elm gate locker code", Viewer(who, local=True), limit=50))

    asyncio.run(go())
    return answers, left


def test_only_a_yes_forgets_and_only_what_was_asked_about(tmp_path: Path) -> None:
    frames: list[Any] = []
    answers, left = talk(tmp_path, ASK, "Yes.", frames=frames)
    assert [f.get("verbatim") for f in frames if f.get("type") == "reply.done"] == [True, True]  # spoken whole, not shortened
    assert answers == [f"I have this: {SOUP} Shall I forget it?", "Okay, I've forgotten that."]
    assert left == {STEW, CAR}  # nor is the request itself, or the answer that repeats it, kept


@pytest.mark.parametrize("then", [(), ("No.",), ("What time is it?",), ("Yes?",), ("Yes, but not today.", "Yes, but wait."), ("Yes, the pasta one.", "No."), ("What time is it?", "Yes."), ("No.", "Yes."), ("Yes, turn off the light.",), ("Okay.",)])
def test_without_a_plain_yes_nothing_is_forgotten(tmp_path: Path, then: tuple[str, ...]) -> None:
    _, left = talk(tmp_path, ASK, *then)
    assert {SOUP, STEW, CAR} <= left


@pytest.mark.parametrize("reply", ["Done, I've forgotten it.", "I found a note about pasta. Is there anything else?", ""])
def test_the_core_asks_whatever_the_model_says(tmp_path: Path, reply: str) -> None:
    answers, left = talk(tmp_path, ASK, reply=reply)
    assert answers == [f"I have this: {SOUP} Shall I forget it?"] and SOUP in left


def test_what_only_shares_a_word_with_it_stays_and_is_not_counted(tmp_path: Path) -> None:
    """A copy of recent words is kept for "that was wrong". Forgetting one note must not take another with it, unread."""
    gate, locker = "My gate code is nine.", "My locker code is seven."
    answers, left = talk(tmp_path, gate, "Forget what I said about locker code.", "Yes.", what="locker code", more=[locker])
    assert answers[-2] == f"I have this: {locker} Shall I forget it?" and answers[-1] == "Okay, I've forgotten that."
    assert gate in left and locker not in left


def test_two_requests_in_one_sentence_are_one_question(tmp_path: Path) -> None:
    answers, left = talk(tmp_path / "a", ASK, "Yes.", what=["the pasta recipe", "the car on Elm"])
    assert "First: The pasta" in answers[0] and "Second: The car" in answers[0] and "those 2 things" in answers[1] and left == {STEW}
    answers, left = talk(tmp_path / "b", ASK, "Yes.", what=["the pasta recipe", "the submarine"])
    assert "found nothing" in answers[0] and answers[0].endswith("Shall I forget it?") and left == {STEW, CAR}


def test_what_else_was_done_is_told_and_then_the_question(tmp_path: Path) -> None:
    answers, _ = talk(tmp_path, ASK, reply="It is noon, and I forgot the recipe.", also=("get_time", {}))
    assert answers[0] == f"It is noon, and I forgot the recipe. Nothing is forgotten yet. I have this: {SOUP} Shall I forget it?"


def test_a_yes_and_something_more_is_asked_again_without_the_model(tmp_path: Path) -> None:
    answers, left = talk(tmp_path, ASK, "Yes, the pasta one.", "Yes.")
    assert answers[1] == "I haven't done anything yet. Shall I forget it? Please say just yes or no." and SOUP not in left


def test_it_is_asked_again_only_once(ctx: ToolContext) -> None:
    first = ForgetRequest(asked(ctx), lambda: 1.0)
    first.answer("Yes, the pasta one.", ctx, assumed=False)
    second = ForgetRequest(first.asked, lambda: 2.0)
    assert second.answer("Yes, the lemon one.", ctx, assumed=False) == "I didn't get a plain yes, so I kept it." and second.asked is None and SOUP in left(ctx)


@pytest.mark.parametrize("hint", ["teen", "restricted", "guest"])
def test_a_yes_with_fewer_rights_than_the_question_is_none(tmp_path: Path, hint: str) -> None:
    _, left = talk(tmp_path, ASK, "Yes.", hints={"Yes.": hint})
    assert SOUP in left


def test_a_long_fact_leaves_the_later_prompts_too(tmp_path: Path) -> None:
    prompts: list[str] = []
    fact = "The pasta recipe " + "takes lemon and butter and thyme and " * 5 + "salt."
    answers, _ = talk(tmp_path, ASK, "Yes.", "Tell me something.", prompts=prompts, more=[fact], what="pasta butter salt")
    assert answers[0].startswith("I have this: The pasta recipe takes lemon") and "and so on" in answers[0] and "butter" not in prompts[-1]


def test_a_model_that_breaks_does_not_hide_what_was_done(tmp_path: Path) -> None:
    answers, _ = talk(tmp_path, ASK, reply=None, also=("set_timer", {"seconds": 600}))
    assert "timer" in answers[0].lower() and "couldn't finish the rest" in answers[0] and answers[0].endswith("Shall I forget it?")


def test_a_guests_turn_in_between_ends_the_question(tmp_path: Path) -> None:
    said = "Should I turn on the light?"
    answers, left = talk(tmp_path, ASK, said, "Yes.", hints={said: "guest"})
    assert SOUP in left and answers[-1] == "I see."


def test_what_is_forgotten_is_in_no_later_prompt(tmp_path: Path) -> None:
    prompts: list[str] = []
    told = SOUP.lower().rstrip(".")
    talk(tmp_path, f"Remember that {told}!", ASK, "Yes.", "Tell me something.", prompts=prompts)
    assert told in prompts[-2].lower() and "pasta" not in prompts[-1].lower()


def test_a_yes_that_is_cut_short_leaves_nothing_in_the_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    plain = ForgetRequest.answer

    def slow(self: ForgetRequest, said: str, ctx: ToolContext, **how: bool) -> str | None:
        out = plain(self, said, ctx, **how)
        if out is not None:
            raise RuntimeError("the turn fails after the store did it")
        return out
    monkeypatch.setattr(ForgetRequest, "answer", slow)
    talk(tmp_path, ASK, "Yes.", "Tell me something.", prompts=prompts, may_fail=True)
    assert "pasta" not in prompts[-1].lower()


def test_a_child_with_a_memory_of_their_own_is_asked_too(tmp_path: Path) -> None:
    kid = {"accounts": {rig.ALICE: {"person": "Kid", "ceiling": "child"}}, "people": {"Kid": {"memory": True}}}
    said = ("I like pasta with a recipe.", ASK)
    _, left = talk(tmp_path / "a", *said, who="Kid", **kid)
    assert said[0] in left
    _, left = talk(tmp_path / "b", *said, "Yes.", who="Kid", **kid)
    assert said[0] not in left


def test_off_the_record_nothing_is_forgotten(tmp_path: Path) -> None:
    _, left = talk(tmp_path, ASK, "Yes.", hints={"Yes.": "off_the_record"})
    assert SOUP in left


# -- the parts -------------------------------------------------------------------------------------------------------


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    memory = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    for who, text in (("Alice", SOUP), ("Alice", STEW), ("Alice", CAR), ("Bo", "Bo has a pasta recipe too.")):
        memory.append(Event(session_id="old", said_by=who, kind="remember", text=text))
    memory.flush()
    return ToolContext(None, memory, "Alice", "s")


def left(ctx: ToolContext, who: str = "Alice") -> set[str]:
    return {e.text for e in ctx.memory.search("pasta recipe stew car", Viewer(who, local=True), limit=50)}


def asked(ctx: ToolContext, what: str = "the pasta recipe", now: float = 0.0) -> Asked:
    request = ForgetRequest(clock=lambda: now)
    out = request.run({"what": what}, ctx)
    assert isinstance(out, Looked) and not isinstance(out, Changed) and out.startswith("Nothing is forgotten yet")
    assert request.asked is not None and request.quiet
    return request.asked


def test_the_closest_are_meant_not_everything_with_one_of_the_words(ctx: ToolContext) -> None:
    assert asked(ctx).texts == (SOUP,)
    assert set(asked(ctx, "recipe").texts) == {SOUP, STEW} and len(asked(ctx, "recipe").read_out) == 2
    assert closest("the", [Event("s", "Alice", "remember", "the end")]) == []


def test_what_somebody_else_said_is_not_offered(ctx: ToolContext) -> None:
    ForgetRequest(asked(ctx, "recipe"), lambda: 1.0).answer("Yes.", ctx, assumed=False)
    assert left(ctx) == {CAR} and left(ctx, "Bo") == {"Bo has a pasta recipe too."}


@pytest.mark.parametrize("said", ["Yes.", "Yeah, forget it.", "Yes please.", "Sure, go ahead.", "Yes, delete them.", "Forget it.", "Yes, I'm sure.", "Yes, forget all of them.", "Okay, yes.", "Yes, please do.", "Yes, that one.", "Yes, forget that one.", "Yes, do that.", "Please do.", "Do that.", "Okay, do that."])
def test_ways_to_say_yes(ctx: ToolContext, said: str) -> None:
    request = ForgetRequest(asked(ctx), lambda: 1.0)
    assert request.answer(said, ctx, assumed=False) == "Okay, I've forgotten that." and SOUP not in left(ctx) and request.gone[0] == SOUP


@pytest.mark.parametrize("said, told", [
    ("No.", "I kept it"), ("No, don't.", "I kept it"), ("Never mind.", "I kept it"), ("Keep it.", "I kept it"), ("No thanks.", "I kept it"),
    ("Don't forget it.", "I kept it"), ("Okay.", None), ("Please.", None), ("Sure is cold.", None), ("Yes, but not today.", "haven't done anything"),
    ("Yes?", "haven't done anything"), ("Forget it, what's the weather?", None), ("Yesterday.", None), ("Forget the car.", None), ("", None)])
def test_what_is_no_yes(ctx: ToolContext, said: str, told: str | None) -> None:
    out = ForgetRequest(asked(ctx), lambda: 1.0).answer(said, ctx, assumed=False)
    assert (out is None if told is None else out is not None and told in out) and SOUP in left(ctx)


def test_the_question_is_for_one_person_and_a_short_time(ctx: ToolContext) -> None:
    before = asked(ctx)
    assert "a while ago, so I kept it" in (ForgetRequest(before, lambda: ANSWER_S + 1).answer("Yes.", ctx, assumed=False) or "")
    assert ForgetRequest(before, lambda: ANSWER_S + 1).answer("Yes, turn on the light.", ctx, assumed=False) is None
    several = ForgetRequest(asked(ctx, "recipe"), lambda: 1.0)
    assert "haven't done anything" in (several.answer("Yes, that one.", ctx, assumed=False) or "")
    ctx.user = "Bo"
    assert ForgetRequest(before, lambda: 1.0).answer("Yes.", ctx, assumed=False) is None
    ctx.user, ctx.guest = "Alice", True
    assert ForgetRequest(before, lambda: 1.0).answer("Yes.", ctx, assumed=False) is None
    ctx.guest = False
    assert SOUP in left(ctx)


def test_too_many_at_once_and_nothing_found_ask_about_nothing(ctx: ToolContext) -> None:
    for i in range(MOST + 1):
        ctx.memory.append(Event("old", "Alice", "remember", f"Garden note {i}."))
    request = ForgetRequest()
    assert "too many" in request.run({"what": "garden note"}, ctx) and request.asked is None
    assert f"{MOST + 1} things like that, too many" in request.line(after_words=False) and "?" not in request.line(after_words=False)
    request.run({"what": "car"}, ctx)
    assert request.asked is not None and request.asked.texts == (CAR,) and request.line(after_words=False).endswith(f"I have this: {CAR} Shall I forget it?")
    request = ForgetRequest()
    assert isinstance(request.run({"what": "submarine"}, ctx), Untried) and request.asked is None
    ctx.no_store = True
    assert isinstance(request.run({"what": "stew"}, ctx), Failed) and request.asked is None


def test_talk_about_a_fact_does_not_count_and_what_repeats_it_goes_too(ctx: ToolContext) -> None:
    for i in range(12):
        ctx.memory.append(Event("old", "Alice", "utterance", f"What was the pasta recipe, take {i}?"))
    ctx.memory.append(Event("old", "Alice", "utterance", f"Remember: {SOUP.upper()}"))
    question = asked(ctx)
    assert len(question.read_out) == 1 and set(question.texts) == {SOUP, f"Remember: {SOUP.upper()}"}
    assert repeats("so, the END!", "The end.") and not repeats("the ending", "the end") and not repeats("anything", "...")


def test_a_long_text_is_shortened_and_everything_is_read_out(ctx: ToolContext) -> None:
    for i in range(MOST):
        ctx.memory.append(Event("old", "Alice", "remember", f"Garden plan {i}: " + "dig and plant " * 20))
    request = ForgetRequest()
    request.run({"what": "garden plan"}, ctx)
    line = request.line(after_words=False)
    assert all(f"Garden plan {i}: dig" in line for i in range(MOST)) and len(line) < 900 and line.endswith("Shall I forget all of them?")


def test_a_search_that_fails_is_not_said_to_have_found_nothing(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ctx.memory.backend, "search", lambda *a, **k: 1 / 0)
    request = ForgetRequest()
    out = request.run({"what": "pasta"}, ctx)
    assert isinstance(out, Failed) and not isinstance(out, Untried) and "can't look through all" in out.said and not request.has_line


def test_a_store_that_fails_is_said_to_have_failed(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    before = asked(ctx)
    monkeypatch.setattr(ctx.memory, "forget", lambda *a: 1 / 0)
    assert "couldn't forget all" in (ForgetRequest(before, lambda: 1.0).answer("Yes.", ctx, assumed=False) or "")


def test_a_store_that_forgets_nothing_is_not_said_to_have(ctx: ToolContext) -> None:
    before = asked(ctx)
    ctx.memory.forget({"texts": [SOUP]}, Viewer("Alice", local=True))
    assert "couldn't" in (ForgetRequest(before, lambda: 1.0).answer("Yes.", ctx, assumed=False) or "")


def test_an_assumed_voice_forgets_nothing_and_is_asked_once_for_more_words(ctx: ToolContext) -> None:
    first = ForgetRequest(asked(ctx), lambda: 1.0)
    line = first.answer("Yes.", ctx, assumed=True)
    assert line is not None and line.startswith("I need to hear a little more") and first.asked is not None and SOUP in left(ctx)
    wanted = line.split("Please say: ")[1]
    again = ForgetRequest(first.asked, lambda: 2.0)
    assert "so I kept it" in str(again.answer(wanted, ctx, assumed=True)) and again.asked is None and SOUP in left(ctx)
    assert ForgetRequest(first.asked, lambda: 2.0).answer(wanted, ctx, assumed=False) == "Okay, I've forgotten that." and SOUP not in left(ctx)


def test_a_question_put_again_for_a_plain_yes_can_still_be_put_again_for_more_words(ctx: ToolContext) -> None:
    first = ForgetRequest(asked(ctx), lambda: 1.0)
    assert "just yes or no" in str(first.answer("Yes, the lemon one.", ctx, assumed=False))
    then = ForgetRequest(first.asked, lambda: 2.0)
    assert "a little more" in str(then.answer("Yes.", ctx, assumed=True)) and then.asked is not None
    last = ForgetRequest(then.asked, lambda: 3.0)
    assert "couldn't tell whose voice" in str(last.answer("Yes.", ctx, assumed=True)) and last.asked is None and SOUP in left(ctx)


def test_the_words_for_several_things_are_a_yes_too_and_an_assumed_no_keeps(ctx: ToolContext) -> None:
    before = asked(ctx, "recipe")
    assert ForgetRequest(before, lambda: 1.0).answer("No.", ctx, assumed=True) == "Okay, I kept them."
    first = ForgetRequest(before, lambda: 1.0)
    wanted = str(first.answer("Yes.", ctx, assumed=True)).split("Please say: ")[1]
    assert ForgetRequest(first.asked, lambda: 2.0).answer(wanted, ctx, assumed=False) == "Okay, I've forgotten those 2 things."


def test_a_yes_in_an_assumed_voice_needs_more_words_that_are_recognized(tmp_path: Path) -> None:
    more = "Yes, please go ahead and forget it."
    answers, left = talk(tmp_path, ASK, "Yes.", how={ASK: "voice", "Yes.": "session"})
    assert answers[1].lower().endswith(more.lower()) and SOUP in left
    answers, left = talk(tmp_path / "2", ASK, "Yes.", more, how={"Yes.": "session", more: "voice"})
    assert answers[2] == "Okay, I've forgotten that." and SOUP not in left


def test_what_may_be_somebody_elses_words_is_not_written_to_the_persons_memory(tmp_path: Path) -> None:
    fact = "The spare key hangs in the garage."

    def model(body: Any) -> rig.Step:
        if "Remember" in body["messages"][-1]["content"] and not rig.tool_results(body):
            return [("call", "remember", {"fact": fact})]
        return [("text", "All right.")]

    async def go() -> None:
        kept: list[Any] = []
        async with rig.voice_call(tmp_path, model, before=kept.append) as (call, _, _):
            def found() -> list[str]:
                kept[0]._memory_policy.flush()
                return [e.text for e in kept[0]._memory_policy.search("spare key garage tulips", Viewer("Alice", local=True), limit=50)]

            line = await call.say(f"Remember this: {fact}", voice=True, how="session")
            assert "not sure who is speaking" in line and "didn't save" in line
            await call.say("I like tulips.", voice=True, how="session")
            assert found() == []
            await call.say("I like tulips.", voice=True, how="session", nearest="alice")
            assert found() == []
            await call.say("I like tulips.", voice=True, how="session", nearest="alice", alike=True)
            assert "I like tulips." in found()
            await call.say(f"Remember this: {fact}", voice=True, how="voice")
            assert fact in found()

    asyncio.run(go())


@pytest.mark.parametrize("site", [{}, {"accounts": {rig.ALICE: {"person": "Kid", "ceiling": "child"}}, "people": {"Kid": {}}}])
def test_all_timers_are_cancelled_only_when_it_is_sure_whose_words_these_are(tmp_path: Path, site: dict[str, Any]) -> None:
    def model(body: Any) -> rig.Step:
        said = body["messages"][-1]["content"]
        if rig.tool_results(body):
            return [("text", "All right.")]
        return [("call", "cancel_timer", {})] if "Cancel" in said else [("call", "set_timer", {"seconds": 3600, "label": "roast"})]

    async def go() -> None:
        async with rig.voice_call(tmp_path, model, **site) as (call, _, _):
            await call.say("Set a timer for one hour for the roast.", voice=True, how="voice")
            line = await call.say("Cancel my timers.", voice=True, how="session")
            assert "no timer was cancelled" in line and "full sentence" in line
            assert "no timer was cancelled" in await call.say("Cancel my timers.", voice=True, how="session", nearest="alice")
            assert "Please say" not in await call.say("Cancel my timers.", voice=True, how="session", nearest="alice", alike=True)
            assert "no such timer" in await call.say("Cancel my timers.", voice=True, how="voice")

    asyncio.run(go())


def test_a_yes_that_sounds_most_like_the_person_recognized_a_moment_ago_is_enough(tmp_path: Path) -> None:
    answers, left = talk(tmp_path / "no_alike", ASK, "Yes.", how={ASK: "voice", "Yes.": "session alice"})
    assert "a little more" in answers[1] and SOUP in left
    answers, left = talk(tmp_path / "alike", ASK, "Yes.", how={ASK: "voice", "Yes.": "session alice alike"})
    assert answers[1] == "Okay, I've forgotten that." and SOUP not in left


def test_forget_marks_private_only_when_found_records_are_not_household_visible(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    # Even when private lookup is allowed, a household-only match leaves touched_private, asked.private and asked.local False.
    ctx.person_visibility = True
    hh_req = ForgetRequest()
    hh_req.run({"what": "the pasta recipe"}, ctx)
    assert hh_req.asked is not None and not hh_req.touched_private and not hh_req.asked.private and not hh_req.asked.local

    # Household match plus a person-private event sharing a word marks private.
    ctx.memory.append(Event("old", "Alice", "remember", "My private pasta note.", visibility="person"))
    ctx.memory.flush()
    priv_req = ForgetRequest()
    priv_req.run({"what": "pasta"}, ctx)
    assert priv_req.asked is not None and priv_req.touched_private and priv_req.asked.private and priv_req.asked.local

    # Too-many branch: household-only stays False; including a private event sets touched_private True.
    for i in range(MOST + 1):
        ctx.memory.append(Event("old", "Alice", "remember", f"Shed item {i}.", visibility="household"))
    ctx.memory.flush()
    many_hh = ForgetRequest()
    many_hh.run({"what": "shed item"}, ctx)
    assert many_hh.has_line and many_hh.asked is None and not many_hh.touched_private
    ctx.memory.append(Event("old", "Alice", "remember", "Shed item secret.", visibility="person"))
    ctx.memory.flush()
    many_priv = ForgetRequest()
    many_priv.run({"what": "shed item"}, ctx)
    assert many_priv.has_line and many_priv.asked is None and many_priv.touched_private

    # Privacy first: unknown event visibility counts as private.
    class _Weird:
        said_by = "Alice"
        kind = "remember"
        text = "mystery fact"
        raw_transcript = ""
        visibility = "custom"
        no_store = False
        guest = False

    monkeypatch.setattr(ctx.memory, "search", lambda *a, **k: [_Weird()])
    weird_req = ForgetRequest()
    weird_req.run({"what": "mystery"}, ctx)
    assert weird_req.asked is not None and weird_req.touched_private and weird_req.asked.private
