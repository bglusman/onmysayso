"""Privacy invariants over the full matrix: utterance phrase x guest x child x device default x user default.

For every combination, one tool-agent turn whose (scripted) model tries a web search:
* a local-only turn (guest, or any mode other than normal) reaches no hosted router, LLM or TTS;
* guest and off-the-record turns persist nothing; private turns persist only person-visible rows;
* children are never offered, and never run, web_search or fetch_url (issue #2);
* private turns never run network tools.
"""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from onmysayso_tools import tools
from onmysayso_memory.memory import LogMemory, MemoryPolicy, Privacy
from onmysayso_router.hedged import HedgedRouter
from test_agent import AUDIO, FakeLLM, Rules, SpyRouter, call, make

MODES = ("normal", "private", "off_the_record")
PHRASES = {"normal": "", "private": "keep this private, ", "off_the_record": "off the record, "}
NETWORK = {"web_search", "fetch_url"}


def strictest(*modes):
    return max(modes, key=MODES.index)


@pytest.mark.parametrize("phrase,guest,child,device_mode,user_mode",
                         list(itertools.product(MODES, (False, True), (False, True), MODES, MODES)))
def test_privacy_matrix(tmp_path, monkeypatch, phrase, guest, child, device_mode, user_mode):
    web = []
    monkeypatch.setattr(tools.BY_NAME["web_search"], "fn", lambda c, a: web.append(a) or "no results")
    script = [call("web_search", query="news"), [("text", "Ok.")]]
    hosted, local = FakeLLM("hosted", list(script)), FakeLLM("local", list(script))
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    tts = []
    a = make([PHRASES[phrase] + "what is in the news today"], hosted=hosted, local=local, memory=mem,
             privacy=Privacy(device_mode=device_mode, user_mode=user_mode), child=child,
             **({"user": "guest", "guest": True} if guest else {}))
    spy = SpyRouter()
    a.c.router = HedgedRouter("hedged", spy, Rules(), 1.0)
    a.c.tts = (24000, lambda s: tts.append("hosted") or iter([np.zeros(1)]))
    a.c.tts_local = (24000, lambda s: tts.append("local") or iter([np.zeros(1)]))
    a.c.tts_hosted = True

    t = a.turn(AUDIO)

    mode = strictest(phrase, device_mode, user_mode)
    assert t.mode == mode
    if guest or mode != "normal":
        assert spy.calls == [] and hosted.calls == [] and "hosted" not in tts
    mem.flush()
    vis = [v for (v,) in mem.backend.db.execute("SELECT visibility FROM events").fetchall()]
    if guest or mode == "off_the_record":
        assert vis == []
    elif mode == "private":
        assert vis and set(vis) == {"person"}
    offered = set((hosted.calls or local.calls)[0]["tools"])
    if child or mode != "normal":
        assert not (offered & NETWORK) and web == []
    else:
        assert NETWORK <= offered and web == [{"query": "news"}]


def test_child_dispatch_refuses_network_tools_even_if_called():
    ctx = tools.ToolContext(None, MemoryPolicy(LogMemory(":memory:")), "kid", "s", child=True)
    for name in sorted(NETWORK):
        assert tools.dispatch(name, {"query": "x", "url": "https://example.com"}, ctx).startswith("refused:")


def test_question_review_requires_explicit_playtest_consent(monkeypatch):
    """Normal play and a declined playtest must never enqueue dialogue for review."""
    from pathlib import Path

    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.questions import Questions, RoomQuestions

    saved = []
    game = RoomQuestions(Questions(review_sink=saved.append), "g", "r", "p")
    game.command("Start the game of questions now")
    game.command("Why do you ask?", lambda a, b: "ok")
    game.command("End the game")
    game.command("Start a playtest game of questions")
    game.command("No")
    game.command("I know the rules")
    game.command("Why do you ask?", lambda a, b: "ok")
    game.command("End the game")
    assert saved == []

    # Positive control establishes that this path can actually enqueue a review.
    # Consent must come from each player before any exchange is saved.
    saved = []
    games = Questions(review_sink=saved.append)
    first = RoomQuestions(games, "g", "r", "a", review_allowed=True)
    second = RoomQuestions(games, "g", "r", "b", review_allowed=True)
    first.command("Start a playtest game of questions")
    first.command("I agree")
    first.command("Two on separate devices")
    second.command("I agree")
    first.command("We know the rules")
    first.command("Why do you ask?", lambda *_: "ok")
    first.command("End the game")
    assert len(saved) == 1


def test_question_review_never_writes_private_queue_without_consent(monkeypatch, tmp_path):
    from pathlib import Path

    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.questions import Questions, RoomQuestions
    from household.reviews import review_sink

    queue = tmp_path / "queue"
    game = RoomQuestions(Questions(review_sink=review_sink(str(queue))), "g", "r", "p")
    game.command("Start a solo questions playtest")
    game.command("No")
    game.command("I know the rules")
    game.command("Why do you ask?", lambda a, b: "ok")
    game.command("End the game")
    assert not queue.exists()


def test_hosted_question_judge_is_adult_normal_only(monkeypatch):
    from pathlib import Path
    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.policy import decide_turn

    for ceiling, mode, guest_hint in itertools.product(
        ("adult", "child", "guest", "household"), MODES, (False, True)
    ):
        decision = decide_turn(ceiling=ceiling, user="Player", mode=mode, guest_hint=guest_hint)
        assert decision.hosted_allowed == (ceiling == "adult" and mode == "normal" and not guest_hint)
        assert not replace(decision, context_private=True).hosted_allowed, "earlier private content is in the prompt"


def test_hosted_skill_router_is_adult_normal_only(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from onmysayso_voice.speakerid.access import Cap

    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.skill_router import SkillRouter, run_routed_skill
    from household.skill_spec import ChoiceRequest, Skill, SkillChoice, SkillRegistry, SkillResult, SkillStatus

    class SpyDecision:
        def __init__(self):
            self.calls = []

        def choose(self, model, state, instructions, options):
            self.calls.append((model, state, instructions, dict(options)))
            return {k: (0.01 if k != "none" else 0.99) for k in options}, None, 1.0

    class SpyChoiceDecision:
        def __init__(self):
            self.calls = []

        def choose(self, model, state, instructions, options):
            self.calls.append((model, state, instructions, dict(options)))
            if "choice_skill" in options:
                return {k: (0.98 if k == "choice_skill" else 0.01) for k in options}, None, 1.0
            return {k: (0.01 if k != "none" else 0.99) for k in options}, None, 1.0

    class DummyLog:
        def __init__(self):
            self.ms = {}
            self.route = {}
            self.offered_tools = frozenset()

        def mark(self, _name):
            pass

    skill = Skill(
        name="sample_skill",
        description="Sample skill for privacy matrix.",
        examples=("run sample",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value=1),
        speak=lambda _r: "Ok.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    choice_skill = Skill(
        name="choice_skill",
        description="Sample skill supplying options for decision picking.",
        examples=("pick option",),
        read_args=lambda _t: None,
        choice=SkillChoice(
            prepare=lambda _t, _o: ChoiceRequest(options={"opt_a": "Option A"}, instructions="Pick one."),
            resolve=lambda _t, _o, _p: {},
        ),
        run=lambda _a, _c: SkillResult(SkillStatus.OK, value=1),
        speak=lambda _r: "Ok.",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    registry = SkillRegistry([skill])
    choice_registry = SkillRegistry([choice_skill])
    ctx = tools.ToolContext(SimpleNamespace(skills=registry), MemoryPolicy(LogMemory(":memory:")), "Player", "s")
    choice_ctx = tools.ToolContext(SimpleNamespace(skills=choice_registry), MemoryPolicy(LogMemory(":memory:")), "Player", "s")

    for ceiling, mode, guest_hint in itertools.product(
        ("adult", "child", "guest", "household", "teen"), MODES, (False, True)
    ):
        decision = decide_turn(ceiling=ceiling, user="Player", mode=mode, guest_hint=guest_hint)
        expected = ceiling == "adult" and mode == "normal" and not guest_hint
        assert decision.hosted_allowed == expected

        # Direct SkillRouter.choose gate
        spy = SpyDecision()
        router = SkillRouter(spy)
        router.choose("run sample", (skill,), decision=decision)
        assert bool(spy.calls) is expected, (ceiling, mode, guest_hint)

        # Direct SkillRouter.choose_option gate
        spy_opt = SpyDecision()
        SkillRouter(spy_opt).choose_option(
            "pick option",
            {"opt_a": "Option A"},
            instructions="Pick one.",
            decision=decision,
        )
        assert bool(spy_opt.calls) is expected, (ceiling, mode, guest_hint, "choose_option")

        # run_routed_skill gate
        spy_routed = SpyDecision()
        routed_router = SkillRouter(spy_routed)
        run_routed_skill(
            "run sample",
            router=routed_router,
            registry=registry,
            ctx=ctx,
            decision=decision,
            mcp=None,
            still_valid=lambda: True,
            cancel=CancelHandle(),
            on_tool=lambda _r: None,
            turn_log=DummyLog(),
        )
        assert bool(spy_routed.calls) is expected, (ceiling, mode, guest_hint)

        # run_routed_skill second-stage choice gate
        spy_choice = SpyChoiceDecision()
        run_routed_skill(
            "pick option",
            router=SkillRouter(spy_choice),
            registry=choice_registry,
            ctx=choice_ctx,
            decision=decision,
            mcp=None,
            still_valid=lambda: True,
            cancel=CancelHandle(),
            on_tool=lambda _r: None,
            turn_log=DummyLog(),
        )
        assert len(spy_choice.calls) == (2 if expected else 0), (ceiling, mode, guest_hint, "choice")

        # Earlier private content in context must also block every path.
        priv_ctx = replace(decision, context_private=True)
        spy_ctx = SpyDecision()
        SkillRouter(spy_ctx).choose("run sample", (skill,), decision=priv_ctx)
        SkillRouter(spy_ctx).choose_option(
            "pick option",
            {"opt_a": "Option A"},
            instructions="Pick one.",
            decision=priv_ctx,
        )
        run_routed_skill(
            "run sample",
            router=SkillRouter(spy_ctx),
            registry=registry,
            ctx=ctx,
            decision=priv_ctx,
            mcp=None,
            still_valid=lambda: True,
            cancel=CancelHandle(),
            on_tool=lambda _r: None,
            turn_log=DummyLog(),
        )
        run_routed_skill(
            "pick option",
            router=SkillRouter(spy_ctx),
            registry=choice_registry,
            ctx=choice_ctx,
            decision=priv_ctx,
            mcp=None,
            still_valid=lambda: True,
            cancel=CancelHandle(),
            on_tool=lambda _r: None,
            turn_log=DummyLog(),
        )
        assert spy_ctx.calls == [], (ceiling, mode, guest_hint, "context_private")

        # Dual-backend SkillRouter: hosted is still called ONLY when expected; non-hosted turns use local_client only.
        dual_hosted, dual_local = SpyDecision(), SpyDecision()
        SkillRouter(dual_hosted, local_client=dual_local).choose("run sample", (skill,), decision=decision)
        assert bool(dual_hosted.calls) is expected
        assert bool(dual_local.calls) is (not expected)
        dual_hosted2, dual_local2 = SpyDecision(), SpyDecision()
        SkillRouter(dual_hosted2, local_client=dual_local2).choose("run sample", (skill,), decision=priv_ctx)
        assert dual_hosted2.calls == [] and len(dual_local2.calls) == 1
