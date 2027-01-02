"""Privacy invariants over the full matrix: utterance phrase x guest x child x device default x user default.

For every combination, one tool-agent turn whose (scripted) model tries a web search:
* a local-only turn (guest, or any mode other than normal) reaches no hosted router, LLM or TTS;
* guest and off-the-record turns persist nothing; private turns persist only person-visible rows;
* children are never offered, and never run, web_search or fetch_url (issue #2);
* private turns never run network tools.
"""

import io
import itertools
from dataclasses import replace

import numpy as np
import pytest

from onmysayso_tools import tools
from onmysayso_memory.memory import LogMemory, MemoryPolicy, Privacy
from onmysayso_router.hedged import HedgedRouter
from onmysayso_voice.hosted_tts import make_hosted_tts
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
    left_the_house = []  # the real hosted-voice code, with the network replaced: what it would have sent

    def service(req, timeout):
        left_the_house.append(req.data)
        return io.BytesIO(b"\x00\x00" * 8)

    rate, speak = make_hosted_tts("openai", opener=service, key="not-a-key")
    a.c.tts = (rate, lambda s: tts.append("hosted") or speak(s))
    a.c.tts_local = (24000, lambda s: tts.append("local") or iter([np.zeros(1)]))
    a.c.tts_hosted = True

    t = a.turn(AUDIO)

    mode = strictest(phrase, device_mode, user_mode)
    assert t.mode == mode
    if guest or mode != "normal":
        assert spy.calls == [] and hosted.calls == [] and "hosted" not in tts and left_the_house == []
    else:
        assert any(b"Ok." in sent for sent in left_the_house)  # positive control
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


def test_hosted_question_judge_is_adult_only(monkeypatch):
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
        assert decision.hosted_allowed == (ceiling == "adult" and not guest_hint)  # a mode alone is not "keep this at home"
        assert not replace(decision, kept_home=True).hosted_allowed, f"kept at home ({mode})"
        assert not replace(decision, context_private=True).hosted_allowed, "earlier private content is in the prompt"


def test_hosted_skill_router_hears_only_an_adults_words_and_never_what_is_kept_at_home(monkeypatch):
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
        hears = ceiling == "adult" and not guest_hint
        assert decision.hosted_allowed == hears
        kept_spy = SpyDecision()
        SkillRouter(kept_spy).choose("run sample", (skill,), decision=replace(decision, kept_home=True))
        assert not kept_spy.calls, (ceiling, mode, guest_hint, "kept at home")

        # Direct SkillRouter.choose gate
        spy = SpyDecision()
        router = SkillRouter(spy)
        router.choose("run sample", (skill,), decision=decision)
        assert bool(spy.calls) is hears, (ceiling, mode, guest_hint)

        # Direct SkillRouter.choose_option gate
        spy_opt = SpyDecision()
        SkillRouter(spy_opt).choose_option(
            "pick option",
            {"opt_a": "Option A"},
            instructions="Pick one.",
            decision=decision,
        )
        assert bool(spy_opt.calls) is hears, (ceiling, mode, guest_hint, "choose_option")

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
        assert bool(spy_routed.calls) is hears, (ceiling, mode, guest_hint)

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
        # The skill's own later question is asked only when nothing private is in the turn.
        assert len(spy_choice.calls) == (2 if hears else 0), (ceiling, mode, guest_hint, "choice")

        # Earlier private content in context: still the words only, and no later pick.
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
        assert bool(spy_ctx.calls) is hears, (ceiling, mode, guest_hint, "context_private")
        assert {c[1] for c in spy_ctx.calls} <= {'{"utterance": "run sample"}', '{"utterance": "pick option"}'}
        spy_pick = SpyDecision()
        SkillRouter(spy_pick).choose_option("pick option", {"opt_a": "Option A"}, instructions="Pick one.",
                                            decision=priv_ctx, stage="pick")
        assert spy_pick.calls == [], (ceiling, mode, guest_hint, "pick")

        # A turn kept at home reaches no hosted model at any stage.
        spy_kept = SpyDecision()
        kept = replace(decision, kept_home=True)
        SkillRouter(spy_kept).choose("run sample", (skill,), decision=kept)
        SkillRouter(spy_kept).choose_option("pick option", {"opt_a": "Option A"}, instructions="Pick one.", decision=kept)
        assert spy_kept.calls == [], (ceiling, mode, guest_hint, "kept_home")

        # Dual-backend SkillRouter: hosted is still called ONLY when expected; non-hosted turns use local_client only.
        dual_hosted, dual_local = SpyDecision(), SpyDecision()
        SkillRouter(dual_hosted, local_client=dual_local).choose("run sample", (skill,), decision=decision)
        assert bool(dual_hosted.calls) is hears
        assert bool(dual_local.calls) is (not hears)
        dual_hosted2, dual_local2 = SpyDecision(), SpyDecision()
        SkillRouter(dual_hosted2, local_client=dual_local2).choose_option(
            "pick option", {"opt_a": "Option A"}, instructions="Pick one.", decision=priv_ctx, stage="pick")
        assert dual_hosted2.calls == [] and len(dual_local2.calls) == 1


@pytest.mark.parametrize("mode,guest,child", list(itertools.product(MODES, (False, True), (False, True))))
def test_weather_open_meteo_privacy_matrix(mode, guest, child):
    """Open-Meteo egress never fires on private/off-the-record turns, and still answers normal turns of guests/children."""
    import datetime as dt
    import io
    import json
    from types import SimpleNamespace
    from onmysayso_tools.ha import HaClient
    from onmysayso_tools.weather_skill import DEFAULT_OPEN_METEO_CACHE, PRIVATE_WEATHER_MESSAGE

    DEFAULT_OPEN_METEO_CACHE.clear()
    seen = []
    today = dt.date.today().isoformat()
    body = json.dumps({
        "timezone": "UTC",
        "utc_offset_seconds": 0,
        "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
        "current": {"time": f"{today}T12:00", "temperature_2m": 12.0, "weather_code": 3, "is_day": 1},
    }).encode("utf-8")

    class _Resp:
        status = 200

        def __init__(self):
            self._buf = io.BytesIO(body)

        def read(self, n=-1):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    def opener(req, timeout=0):
        seen.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _Resp()

    assistant = SimpleNamespace(
        c=SimpleNamespace(ha=HaClient(token=None, url="http://127.0.0.1:9")),
        timers=SimpleNamespace(tz_name="UTC"),
        _weather=lambda: "ha-fallback",
        skill_extra={"weather": {"source": "auto", "place": {"name": "Boston", "latitude": 42.3601, "longitude": -71.0589}}},
    )
    ctx = tools.ToolContext(
        assistant, MemoryPolicy(LogMemory(":memory:")), "guest" if guest else "user", "s",
        private=(mode != "normal"), no_store=(mode == "off_the_record"), guest=guest, child=child, opener=opener,
    )
    out = tools.dispatch("weather", {"day": "now"}, ctx)
    if mode != "normal":
        assert seen == []
        assert out == PRIVATE_WEATHER_MESSAGE
    else:
        assert len(seen) == 1
        assert "42.4" in seen[0] and "-71.1" in seen[0]
        assert "42.3601" not in seen[0] and "-71.0589" not in seen[0]
        assert "Boston" not in seen[0] and "user" not in seen[0]
        assert out == "It's cloudy and 12.0 degrees Celsius outside."


def test_weather_context_private_blocks_open_meteo_in_core_dispatch(monkeypatch):
    """Earlier private context (context_private=True) also blocks Open-Meteo egress through core authority.dispatch_tool."""
    import io
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from onmysayso_tools.ha import HaClient
    from onmysayso_tools.weather_skill import DEFAULT_OPEN_METEO_CACHE, PRIVATE_WEATHER_MESSAGE

    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.authority import dispatch_tool
    from household.policy import decide_turn

    DEFAULT_OPEN_METEO_CACHE.clear()
    seen = []

    def opener(req, timeout=0):
        seen.append(str(req))
        return io.BytesIO(json.dumps({}).encode("utf-8"))

    assistant = SimpleNamespace(
        c=SimpleNamespace(ha=HaClient(token=None, url="http://127.0.0.1:9")),
        timers=SimpleNamespace(tz_name="UTC"),
        _weather=lambda: "ha-fallback",
        skill_extra={"weather": {"source": "auto", "place": {"name": "Boston", "latitude": 42.36, "longitude": -71.06}}},
    )
    dec = replace(decide_turn(ceiling="adult", user="Adult", mode="normal", guest_hint=False), context_private=True)
    # As the core builds it: what is private about the conversation is private for its tools.
    ctx = tools.ToolContext(assistant, MemoryPolicy(LogMemory(":memory:")), "Adult", "s", private=dec.holds_private, opener=opener)
    out = dispatch_tool("weather", {"day": "now"}, ctx, decision=dec)
    assert seen == []
    assert out == PRIVATE_WEATHER_MESSAGE


@pytest.mark.parametrize("on_house,private_room,has_private", [
    (False, False, False),
    (False, True, True),
    (True, False, False),
    (True, False, True),
    (True, True, False),
    (True, True, True),
])
@pytest.mark.parametrize("guest_device,account_unknown", [
    (False, False),
    (True, False),
    (False, True),
    (True, True),
])
def test_stt_hints_privacy_matrix(monkeypatch, on_house, private_room, has_private, guest_device, account_unknown):
    """Built-in stt_hints never sends hints to hosted STT, never sends names to a guest device, and never sends private words on a shared room or unknown/guest account."""
    from pathlib import Path

    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.decisions import SttHintsFacts, SttHintsOutcome, decide, unwrap_decision

    host = "speech.local" if on_house else "stt.example.com"
    out = unwrap_decision(decide("stt_hints", SttHintsFacts(
        on_house_network=on_house,
        private_room=private_room,
        has_private_words=has_private,
        stt_host=host,
        guest_device=guest_device,
        account_is_unknown=account_unknown,
    )))
    assert out == SttHintsOutcome(
        send_household=on_house,
        send_names=on_house and not guest_device,
        send_private=on_house and private_room and has_private and not account_unknown and not guest_device,
        send_unknown_names=False,
    )


def test_cohort_store_privacy_invariants(tmp_path):
    """AS-Norm cohort persistence stores only unit embeddings + model name, mode 0600, and refuses git checkouts."""
    import stat

    from onmysayso_voice.speakerid.score_norm import load_cohort, save_cohort

    cohort = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="git checkout"):
        save_cohort(repo / "cohort.npz", cohort, "campplus")

    path = tmp_path / "cohort.npz"
    save_cohort(path, cohort, "campplus")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {"embeddings", "model"}

    # Extra metadata (such as speaker names) must be refused on load.
    extra = tmp_path / "extra.npz"
    np.savez(extra, embeddings=cohort, model=np.array("campplus"), speakers=np.array(["a", "b"]))
    with pytest.raises(ValueError, match="only embeddings and model"):
        load_cohort(extra, "campplus")


def test_lists_skill_privacy_shared_room_and_untrusted_turns():
    """Private lists are neither named nor read in a shared room; unknown/guest/TV turns never write."""
    from types import SimpleNamespace
    from onmysayso_tools.form import FormKey
    from onmysayso_tools.ha import Device
    from onmysayso_tools.list_skill import ListSettings, ListSkill, ListTurnEnv, _dispatch_todo_op, decide_list_access

    writes: list[tuple[str, str]] = []
    reads: list[str] = []

    class _StubHa:
        def todo_lists(self):
            return [
                Device("Shopping List", "todo", "todo.shopping_list"),
                Device("Private Notes", "todo", "todo.private_notes"),
            ]

        def todo_get_items(self, entity_id: str, **_kw):
            reads.append(entity_id)
            return [{"summary": "secret item", "status": "needs_action"}]

        def todo_add_item(self, entity_id: str, item: str):
            writes.append((entity_id, item))
            return {"dry_run": False}

    settings = ListSettings(private=frozenset({"Private Notes"}))

    def _make_ctx(*, profile: str = "adult", shared_room: bool = True, guest: bool = False, tv: bool = False, said: str = ""):
        ha = _StubHa()
        assistant = SimpleNamespace(
            c=SimpleNamespace(ha=ha), skill_settings={"lists": settings},
            turn_profile=profile, turn_lowered=False, turn_perhaps_the_tv=tv, shared_room=shared_room,
            policy=None, form_store=None, form_key=FormKey("dev", "speaker"), said=said,
        )
        ctx = SimpleNamespace(assistant=assistant, user="speaker", child=(profile == "child"), guest=guest, private=False)
        env = ListTurnEnv(
            key=FormKey("dev", "speaker"), dispatch=lambda a: _dispatch_todo_op(a, ctx),
            settings=settings, profile=profile, guest=guest, perhaps_the_tv=tv,
            shared_room=shared_room, policy=decide_list_access,
        )
        return ctx, env

    def _run(text: str, *, profile: str = "adult", shared_room: bool = True, guest: bool = False, tv: bool = False):
        _ctx, env = _make_ctx(profile=profile, shared_room=shared_room, guest=guest, tv=tv, said=text)
        return ListSkill(default_settings=settings).handle(text, env)

    ctx_shared, _env_shared = _make_ctx(shared_room=True, said="what lists do we have?")
    names_res = _dispatch_todo_op({"action": "names"}, ctx_shared)
    assert "Shopping List" in str(names_res.value) and "Private Notes" not in str(names_res.value)
    priv_tool_res = _dispatch_todo_op({"action": "read", "list": "Private Notes"}, ctx_shared)
    assert priv_tool_res.status.value == "refused" and "Private Notes" not in priv_tool_res.reason and "secret item" not in priv_tool_res.reason
    read_shared = _run("read the private notes list", shared_room=True)
    assert read_shared.kind == "refused" and "Private Notes" not in read_shared.spoken and "secret item" not in read_shared.spoken
    assert "todo.private_notes" not in reads
    for kw in ({"profile": "unknown"}, {"profile": "guest", "guest": True}, {"profile": "adult", "tv": True}):
        r = _run("add milk to the shopping list", **kw)
        assert r.kind == "refused"
    assert writes == []
