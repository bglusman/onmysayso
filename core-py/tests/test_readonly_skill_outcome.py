"""Tests for explicit outcomes for failing or refused read-only skills."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from onmysayso_tools.outcome import Failed, Looked, LookupFailed, went_wrong
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap

from household.action_facts import TurnFacts
from household.authority import dispatch_tool
from household.brain import HouseholdAgent, _TurnLog
from household.llm import CancelHandle
from household.policy import decide_turn
from household.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus


def _skill(name: str, run: Any, *, speak_text: str = "Couldn't check.") -> Skill:
    return Skill(
        name=name,
        description="Read-only test skill.",
        examples=("check status",),
        read_args=lambda _t: {},
        run=run,
        speak=lambda _r: speak_text,
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )


def _agent_for(registry: SkillRegistry, llm: Any, *, programs: Any = None) -> tuple[HouseholdAgent, Any]:
    memory = SimpleNamespace(
        _session="s",
        profile=lambda _v: "",
        open_items=lambda _v: [],
        recent=lambda _v: [],
        search=lambda *_a: [],
    )
    assistant = SimpleNamespace(
        skills=registry,
        skill_router=None,
        questions=None,
        socratic=None,
        listening=None,
        recipe_cursors=None,
        programs=programs,
        home=None,
        media=None,
        recipes=None,
        mcp=None,
        forgetting=None,
        speaker_voice=None,
        timers=SimpleNamespace(remaining=lambda: []),
    )
    agent = HouseholdAgent(
        hosted=None,
        local=llm,
        memory=memory,  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
        user="Tester",
        guest=False,
        local_is_private=True,
    )
    return agent, assistant


def test_outcome_helpers_are_explicit_not_guessed_from_text() -> None:
    assert went_wrong(LookupFailed("secret-backend-detail")) is True
    assert went_wrong(Looked("Error handling is fine.")) is False
    assert went_wrong(Looked("failed to mention earlier: it is sunny")) is False


@pytest.mark.parametrize(
    "name,run,prefix",
    [
        ("ro_bare_fail", lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="upstream unavailable"), "failed:"),
        ("ro_crash", lambda _a, _c: (_ for _ in ()).throw(RuntimeError("boom")), "failed:"),
        ("ro_bare_refuse", lambda _a, _c: SkillResult(SkillStatus.REFUSED, reason="internal-rule"), "refused:"),
        ("ro_fail_prefix", lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="failed_check"), "failed:"),
        ("ro_err_prefix", lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="error_code"), "failed:"),
        ("ro_ref_prefix", lambda _a, _c: SkillResult(SkillStatus.REFUSED, reason="refused_by_rule"), "refused:"),
    ],
)
def test_dispatch_tool_returns_explicit_lookup_failed_for_readonly_skills(
    name: str, run: Any, prefix: str
) -> None:
    registry = SkillRegistry((_skill(name, run),))
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry, mcp=None, home=None), None, "Tester", "s")  # type: ignore[arg-type]

    out = dispatch_tool(name, {}, ctx, decision=dec)
    assert isinstance(out, LookupFailed), type(out)
    assert not isinstance(out, Failed)
    assert went_wrong(out) is True
    assert str(out).startswith(prefix), out

    facts = TurnFacts.of("check status", (), skills=registry)
    facts.add(name, {}, out)
    assert facts.looked is False
    assert facts.failed == []
    assert len(facts.lookup_failed) == 1
    assert facts.holds is True
    assert facts.lookup_report() == "Couldn't check."


@pytest.mark.parametrize(
    "run,prefix,reason_fragment,spoken",
    [
        (lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="secret-backend-detail"), "failed:", "secret-backend-detail", "Couldn't check."),
        (lambda _a, _c: (_ for _ in ()).throw(RuntimeError("boom")), "failed:", "RuntimeError", "Couldn't check."),
        (lambda _a, _c: SkillResult(SkillStatus.REFUSED, reason="internal-rule"), "refused:", "internal-rule", "Not allowed."),
    ],
)
def test_agent_tells_model_it_failed_and_never_speaks_reason_as_answer(
    run: Any, prefix: str, reason_fragment: str, spoken: str
) -> None:
    skill = _skill("status_check", run, speak_text=spoken)
    registry = SkillRegistry((skill,))
    seen_tool_contents: list[str] = []

    class RepeatingLLM:
        name = "local:repeat"

        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del tools, cancel, must_call_within
            self.step += 1
            if self.step == 1:
                yield ("tool_calls", [{"id": "c1", "name": "status_check", "args": {}}])
            else:
                for m in messages:
                    if m.get("role") == "tool":
                        seen_tool_contents.append(str(m.get("content")))
                # Model ignores failure and tries to present the bare reason as the answer.
                yield ("text", reason_fragment)

    agent, _ = _agent_for(registry, RepeatingLLM())
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("check status", decision=dec, turn_id="t1", turn_log=turn_log, cancel=CancelHandle()))

    assert seen_tool_contents and seen_tool_contents[0].startswith(prefix)
    assert reason_fragment in seen_tool_contents[0]
    assert reason_fragment not in reply
    assert reply == spoken


def test_readonly_skill_ok_result_is_spoken_normally_even_if_it_starts_with_error() -> None:
    skill = _skill(
        "doc_tip",
        lambda _a, _c: SkillResult(SkillStatus.OK, value="Error handling works."),
        speak_text="Error handling works.",
    )
    registry = SkillRegistry((skill,))

    class OkLLM:
        name = "local:ok"

        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel, must_call_within
            self.step += 1
            if self.step == 1:
                yield ("tool_calls", [{"id": "c1", "name": "doc_tip", "args": {}}])
            else:
                yield ("text", "The tip says: Error handling works.")

    agent, _ = _agent_for(registry, OkLLM())
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("give me a tip", decision=dec, turn_id="t2", turn_log=turn_log, cancel=CancelHandle()))
    assert reply == "The tip says: Error handling works."
    assert turn_log.facts is not None
    assert turn_log.facts.looked is True
    assert turn_log.facts.lookup_failed == []


def test_program_calling_failing_readonly_skill_stops_with_skills_message_and_agent_blocks_reason() -> None:
    pytest.importorskip("lupa")
    from onmysayso_programs.types import ProgramLimits

    from household.programs import ActiveProgramRegistry, CoreHostTools, TurnPrograms, _Job

    skill = _skill(
        "status_check",
        lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="secret-backend-detail"),
        speak_text="couldn't check that",
    )
    registry = SkillRegistry((skill,))
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)

    # Background program stops and uses the explicit LookupFailed.said text instead of generic Failed.said.
    ctx = ToolContext(SimpleNamespace(skills=registry, mcp=None, home=None), None, "Tester", "s")  # type: ignore[arg-type]
    job = _Job(owner="tester", session="s", device="hh-tester", asked="check", zone=None)
    job.later = ctx
    host = CoreHostTools(ctx, decision=dec, job=job, decide=lambda: dec)
    res = host.call("status_check", {})
    assert isinstance(res, LookupFailed)
    assert job.cancel.is_set()
    assert job.why == "couldn't check that"

    # Foreground program called by the model: TurnFacts captures LookupFailed and agent blocks the bare reason.
    class ProgramLLM:
        name = "local:prog"

        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel, must_call_within
            self.step += 1
            if self.step == 1:
                yield ("tool_calls", [{"id": "c1", "name": "run_program", "args": {"code": 'return call("status_check", {})'}}])
            else:
                yield ("text", "secret-backend-detail")

    prog = TurnPrograms(ProgramLimits(), registry=ActiveProgramRegistry(), key="t-prog")
    agent, assistant = _agent_for(registry, ProgramLLM(), programs=prog)
    del assistant
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("run my check", decision=dec, turn_id="t3", turn_log=turn_log, cancel=CancelHandle()))
    assert "secret-backend-detail" not in reply
    assert reply == "Couldn't check that."


def test_failed_lookup_cleared_by_corrected_retry_and_same_call_retry() -> None:
    calls = 0

    def dice_run(args: dict[str, Any], _ctx: Any) -> SkillResult:
        nonlocal calls
        calls += 1
        if args.get("count") != 2:
            return SkillResult(SkillStatus.FAILED, reason="invalid dice arguments")
        return SkillResult(SkillStatus.OK, value="3 and 5")

    skill = _skill("dice_roll", dice_run, speak_text="couldn't roll the dice")
    registry = SkillRegistry((skill,))

    class RetryLLM:
        name = "local:retry"

        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel, must_call_within
            self.step += 1
            if self.step == 1:
                yield ("tool_calls", [{"id": "c1", "name": "dice_roll", "args": {"count": "two"}}])
            elif self.step == 2:
                yield ("tool_calls", [{"id": "c2", "name": "dice_roll", "args": {"count": 2}}])
            else:
                yield ("text", "You rolled 3 and 5.")

    agent, _ = _agent_for(registry, RetryLLM())
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("roll two dice", decision=dec, turn_id="t-retry", turn_log=turn_log, cancel=CancelHandle()))
    assert calls == 2
    assert reply == "You rolled 3 and 5."
    assert turn_log.facts is not None
    assert turn_log.facts.lookup_failed == []

    # Same-call transient failure cleared in a later step.
    facts = TurnFacts.of("check status", (), skills=registry)
    facts.step = 1
    facts.add("dice_roll", {"count": 2}, LookupFailed("failed: timeout", "couldn't roll the dice"))
    facts.step = 2
    facts.add("dice_roll", {"count": 2}, Looked("3 and 5"))
    assert facts.lookup_failed == []

    # Refusal is NOT cleared by a different call to the same tool; failure is NOT cleared by another tool.
    facts = TurnFacts.of("check status", (), skills=registry)
    facts.step = 1
    facts.add("dice_roll", {"count": 1}, LookupFailed("refused: not allowed", "not allowed"))
    facts.add("status_check", {}, LookupFailed("failed: timeout", "couldn't check"))
    facts.step = 2
    facts.add("dice_roll", {"count": 2}, Looked("3 and 5"))
    facts.add("other_tool", {}, Looked("ok"))
    assert len(facts.lookup_failed) == 2


def test_change_beside_failed_lookup_reports_both_and_suppresses_model_text() -> None:
    from onmysayso_tools.outcome import Changed

    skill = _skill("dice_roll", lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="secret-backend-detail"), speak_text="couldn't roll the dice")
    registry = SkillRegistry((skill,))

    class FakeHome:
        def phrases(self) -> tuple[str, ...]:
            return ("hall lamp",)

        def schema(self, **_kw: Any) -> dict[str, Any]:
            return {"type": "function", "function": {"name": "home_assistant", "parameters": {"type": "object", "properties": {"request": {"type": "string"}}}}}

        def target_screening_names(self, **_kw: Any) -> tuple[tuple[str, str], ...]:
            return ()

        def offered_names(self, **_kw: Any) -> tuple[tuple[str, str], ...]:
            return ()

        def run(self, _args: dict[str, Any], **_kw: Any) -> str:
            return Changed("turned off the hall lamp", "the hall lamp is off", named="the hall lamp is off", name="Hall Lamp")

        def find(self, _text: str, **_kw: Any) -> list[Any]:
            return []

        def state_of(self, _found: Any) -> list[str]:
            return []

    class BothLLM:
        name = "local:both"

        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel, must_call_within
            self.step += 1
            if self.step == 1:
                yield ("tool_calls", [
                    {"id": "c1", "name": "home_assistant", "args": {"request": "turn off the hall lamp"}},
                    {"id": "c2", "name": "dice_roll", "args": {}},
                ])
            else:
                yield ("text", "secret-backend-detail")

    agent, assistant = _agent_for(registry, BothLLM())
    assistant.home = FakeHome()
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("turn off the hall lamp and roll the dice", decision=dec, turn_id="t-both", turn_log=turn_log, cancel=CancelHandle()))
    assert "secret-backend-detail" not in reply
    assert reply == "The hall lamp is off. Couldn't roll the dice."
    assert turn_log.must_hear is True


def test_background_program_started_beside_failed_lookup_reports_both() -> None:
    pytest.importorskip("lupa")
    from onmysayso_programs.types import ProgramLimits

    from household.programs import ActiveProgramRegistry, BackgroundPrograms, GoesOn, STARTED, TurnPrograms

    skill = _skill("status_check", lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="secret-backend-detail"), speak_text="couldn't check")
    registry = SkillRegistry((skill,))
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)

    class ProgAndFailLLM:
        name = "local:prog-fail"

        def __init__(self, *, with_time: bool = False) -> None:
            self.step = 0
            self.with_time = with_time

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel, must_call_within
            self.step += 1
            if self.step == 1:
                calls = [
                    {"id": "c1", "name": "run_program", "args": {"code": "sleep(10)"}},
                    {"id": "c2", "name": "status_check", "args": {}},
                ]
                if self.with_time:
                    calls.append({"id": "c3", "name": "get_time", "args": {}})
                yield ("tool_calls", calls)
            else:
                yield ("text", "secret-backend-detail")

    def make_prog(key: str) -> tuple[TurnPrograms, BackgroundPrograms]:
        limits = ProgramLimits(max_runtime_s=30, max_sleep_s=30)
        bg = BackgroundPrograms(limits=limits, per_person=2, tell=lambda *_a: None)
        prog = TurnPrograms(limits, registry=ActiveProgramRegistry(), key=key, foreground_s=1.0, turn_s=10.0)
        prog.goes_on = GoesOn(
            programs=bg,
            owner="tester",
            session="s",
            device="hh-tester",
            asked="start later and check status",
            assistant=lambda: SimpleNamespace(skills=registry, mcp=None, home=None),
            decide=lambda: dec,
        )
        return prog, bg

    # Case 1: only program + failing lookup (breaks immediately after STARTED).
    prog, bg = make_prog("t-bg-1")
    agent, _ = _agent_for(registry, ProgAndFailLLM(with_time=False), programs=prog)
    turn_log = _TurnLog()
    try:
        reply = "".join(agent.run_turn("start later and check status", decision=dec, turn_id="t-bg-1", turn_log=turn_log, cancel=CancelHandle()))
        assert prog.started
        assert STARTED in reply
        assert "Couldn't check." in reply
        assert "secret-backend-detail" not in reply
        assert turn_log.must_hear is True
    finally:
        bg.shutdown()
        prog.registry.cancel_all()

    # Case 2: program + failing lookup + plain tool (continues to step 2 without repeating STARTED).
    prog2, bg2 = make_prog("t-bg-2")
    agent2, _ = _agent_for(registry, ProgAndFailLLM(with_time=True), programs=prog2)
    turn_log2 = _TurnLog()
    try:
        reply2 = "".join(agent2.run_turn("start later, check status and time", decision=dec, turn_id="t-bg-2", turn_log=turn_log2, cancel=CancelHandle()))
        assert prog2.started
        assert reply2.count(STARTED) == 1
        assert "started" in reply2.lower()
        assert "Couldn't check." in reply2
        assert "secret-backend-detail" not in reply2
        assert "rest has started" not in reply2.lower()
    finally:
        bg2.shutdown()
        prog2.registry.cancel_all()


def test_media_readonly_refusal_on_private_turn_returns_lookup_failed() -> None:
    registry = SkillRegistry()
    dec = decide_turn(ceiling="adult", user="Tester", mode="private", guest_hint=False)
    ctx = ToolContext(SimpleNamespace(skills=registry, mcp=None, home=None, media=object()), None, "Tester", "s")  # type: ignore[arg-type]

    out = dispatch_tool("media", {"action": "now_playing"}, ctx, decision=dec)
    assert isinstance(out, LookupFailed), type(out)
    assert not isinstance(out, Failed)
    assert out.said == "I can't use the speakers on a private or off-the-record turn"

    facts = TurnFacts.of("what is playing", (), skills=registry)
    facts.add("media", {"action": "now_playing"}, out)
    assert facts.failed == []
    assert len(facts.lookup_failed) == 1
    assert facts.holds is True
    assert facts.lookup_report() == "I can't use the speakers on a private or off-the-record turn."


def test_lookup_failed_with_concerns_skips_extra_choose_step() -> None:
    skill = _skill("status_check", lambda _a, _c: SkillResult(SkillStatus.FAILED, reason="timeout"), speak_text="couldn't check")
    registry = SkillRegistry((skill,))
    seen_choices: list[float | None] = []

    class FakeHome:
        def phrases(self) -> tuple[str, ...]:
            return ("hall lamp",)

        def schema(self, **_kw: Any) -> dict[str, Any]:
            return {"type": "function", "function": {"name": "home_assistant", "parameters": {"type": "object", "properties": {"request": {"type": "string"}}}}}

        def target_screening_names(self, **_kw: Any) -> tuple[tuple[str, str], ...]:
            return ()

        def offered_names(self, **_kw: Any) -> tuple[tuple[str, str], ...]:
            return ()

        def find(self, _text: str, **_kw: Any) -> list[Any]:
            return []

        def state_of(self, _found: Any) -> list[str]:
            return []

    class ConcernLLM:
        name = "local:concern"

        def __init__(self) -> None:
            self.step = 0

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel
            seen_choices.append(must_call_within)
            self.step += 1
            if self.step == 1:
                yield ("tool_calls", [{"id": "c1", "name": "status_check", "args": {}}])
            else:
                yield ("text", "I think the hall lamp is fine.")

    agent, assistant = _agent_for(registry, ConcernLLM())
    assistant.home = FakeHome()
    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("check the hall lamp", decision=dec, turn_id="t-concern", turn_log=turn_log, cancel=CancelHandle()))
    assert reply == "Couldn't check."
    assert seen_choices == [None, None]
    assert "asked the model to choose between a tool and no_action" not in turn_log.notes


def test_working_lookup_and_failed_lookup_in_same_turn_tell_both() -> None:
    from onmysayso_tools.ha import HaError
    from onmysayso_tools.media import MediaConfig, MediaTool

    class UnreachableHa:
        def state(self, _entity: str) -> dict[str, Any]:
            raise HaError("cannot reach the kitchen speaker")

    media = MediaTool(
        UnreachableHa(),  # type: ignore[arg-type]
        MediaConfig(speakers={"kitchen": "media_player.kitchen"}, default_room="kitchen", music_backend="none"),
    )
    registry = SkillRegistry()

    class TwoLookupsLLM:
        name = "local:two-lookups"

        def __init__(self, final_text: str) -> None:
            self.step = 0
            self.final_text = final_text

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, must_call_within: float | None = None) -> Any:
            del messages, tools, cancel, must_call_within
            self.step += 1
            if self.step == 1:
                yield ("tool_calls", [
                    {"id": "c1", "name": "get_time", "args": {}},
                    {"id": "c2", "name": "media", "args": {"action": "now_playing", "room": "kitchen"}},
                ])
            else:
                yield ("text", self.final_text)

    dec = decide_turn(ceiling="adult", user="Tester", mode="normal", guest_hint=False)

    # Model mentions both answers: neither the time nor the failure is dropped.
    agent, assistant = _agent_for(registry, TwoLookupsLLM("It's ten past four. I can't reach the kitchen speaker."))
    assistant.media = media
    turn_log = _TurnLog()
    reply = "".join(agent.run_turn("what time is it and what's on in the kitchen", decision=dec, turn_id="t-two-1", turn_log=turn_log, cancel=CancelHandle()))
    assert turn_log.facts is not None
    assert turn_log.facts.looked is True
    assert len(turn_log.facts.lookup_failed) == 1
    assert "It's ten past four." in reply
    assert "I can't reach the kitchen speaker." in reply
    assert "That didn't work." in reply
    assert turn_log.must_hear is True

    # Model mentions only the time: core still reports the failed lookup too.
    agent2, assistant2 = _agent_for(registry, TwoLookupsLLM("It's ten past four."))
    assistant2.media = media
    turn_log2 = _TurnLog()
    reply2 = "".join(agent2.run_turn("what time is it and what's on in the kitchen", decision=dec, turn_id="t-two-2", turn_log=turn_log2, cancel=CancelHandle()))
    assert "It's ten past four." in reply2
    assert "That didn't work." in reply2
    assert turn_log2.must_hear is True
