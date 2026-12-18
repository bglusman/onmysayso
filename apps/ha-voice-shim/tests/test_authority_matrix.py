"""The authority matrix at the entry point: request shape x wiring, through ``chat`` with a spy on every shim tool,
skill and memory dispatch. Whatever the wiring (fast path off, router off, router on declining, router on routing a
device skill; identity off/learn/enforce; device profile) and whatever the request shape (new user turn, tool-result
follow-up of a known or an unknown turn, assistant last, no messages), the expected dispatch DID happen with exactly
the access the shape allows (two-sided: too wide and too narrow both fail), the memory store saw the right viewer,
and what the model was offered matches the tier. Why: a follow-up used to run unrestricted when the tier
was not carried through.
"""

import itertools
import sys
import types

import pytest
from librarian_memory.memory import Viewer
from librarian_voice.speakerid import Decision, IdentityLedger, Policy, Role, Tier
from librarian_voice.speakerid.access import ALL, PROFILES, Cap, DeviceProfile, IdentityConfig, IdentityMode
from librarian_voice.speakerid.policy import Evidence

from ha_voice_shim.identity import TOOL_CAP, IdentityRuntime
from ha_voice_shim.server import chat
from ha_voice_shim.skills import SkillResult

TEXT = "remember that I like tea"
CHILD = Decision("kid", Tier.RESTRICTED, 0.9, 0.5, "ok", ("kid",), Evidence((), False))
SHAPES = ("new_turn", "new_unmatched", "follow_up_known", "follow_up_unknown", "assistant_last", "empty")
TEXT_SHAPES = ("new_turn", "new_unmatched")  # carry an utterance: the router sees them and the tier is resolved from it
WIRINGS = ("fast_off", "router_off", "router_llm", "router_skill")
MODES = (IdentityMode.OFF, IdentityMode.LEARN, IdentityMode.ENFORCE)
PROFILE_CAPS = {p: PROFILES[p.base] for p in DeviceProfile}
MODEL_ORDER = ("memory_search", "remember", "get_time", "set_timer")  # the shim tools a model may name, in call order
# Hand-written, independent of PROFILES and TOOL_CAP: the child and unknown tiers get a local answer and timers, and of
# the shim tools the model may name only get_time and set_timer. Widening either tier in the implementation fails here.
CHILD_TIER_CAPS = Cap.LOCAL_ANSWER | Cap.TIMERS
CHILD_TIER_TOOLS = ["get_time", "set_timer"]
OWNER = "robin"  # ShimTools' default user: the device owner
LIGHT = {"type": "function", "function": {"name": "intent__HassTurnOn", "parameters": {}}}
READ = {"type": "function", "function": {"name": "llm__GetDateTime", "parameters": {}}}


def is_active(mode: IdentityMode, profile: DeviceProfile) -> bool:
    """Identity applies: a mode other than off, or a device profile other than the shipped personal one."""
    return mode != IdentityMode.OFF or profile != DeviceProfile.PERSONAL


def expected_caps(shape: str, mode: IdentityMode, profile: DeviceProfile) -> Cap:
    """Exactly what a turn of this shape gets (ALL when identity is off: no access object, nothing restricts). The
    device's own tier; on a personal device in enforce mode the decision that placed the speaker as a child lowers it
    (a shared or child device is only ever raised by voice); a turn whose speaker cannot be known (a follow-up the
    shim never saw, assistant last, no messages) is the unknown profile on top of the device tier. A new turn whose
    voice matches nobody (``new_unmatched``) is an unknown voice on a personal device in enforce mode."""
    if not is_active(mode, profile):
        return ALL
    caps = PROFILE_CAPS[profile]
    if shape == "new_unmatched":
        return caps & PROFILES["unknown"] if mode == IdentityMode.ENFORCE and profile == DeviceProfile.PERSONAL else caps
    if shape in ("follow_up_unknown", "assistant_last", "empty"):
        return caps & PROFILES["unknown"]
    return caps & PROFILES["child"] if mode == IdentityMode.ENFORCE and profile == DeviceProfile.PERSONAL else caps


def expected_effects(wiring: str, shape: str, caps: Cap) -> tuple[int, list[str]]:
    """(Skills.run calls, shim tools dispatched), stated per wiring and shape.
    fast_off: there is no shim and no router, so nothing is ever dispatched (the model is offered only HA tools).
    router_off / router_llm: no skill runs; the model's shim tool calls run when the tier may run each of them.
    router_skill: only a NEW user turn (matched or not) is routed (the other shapes carry no utterance, so no skill runs and the model
    answers); the routed device skill runs only if the tier may control devices, and then no LLM call happens."""
    allowed = [n for n in MODEL_ORDER if not TOOL_CAP[n] & ~caps]
    if wiring == "fast_off":
        return 0, []
    if wiring == "router_skill" and shape in TEXT_SHAPES and Cap.DEVICE_CONTROL in caps:
        return 1, []
    return 0, allowed


class SpyMemory:
    name = "spy"

    def __init__(self):
        self.searches, self.events = [], []

    def session_id(self):
        return "s1"

    def append(self, e):
        self.events.append(e)

    def search(self, query, viewer, scope="person", limit=5):
        self.searches.append(viewer)
        return []


def messages_for(shape: str) -> list[dict]:
    first = [{"role": "system", "content": "sys"}, {"role": "user", "content": TEXT}]
    tool_turn = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "llm__GetDateTime"}}]},
                 {"role": "tool", "content": "ctx"}]
    return {"new_turn": first, "new_unmatched": [{"role": "system", "content": "sys"},
                                                 {"role": "user", "content": "a stranger asks for something"}], "follow_up_known": first + tool_turn, "follow_up_unknown": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "something never seen"}, *tool_turn],
        "assistant_last": [*first, {"role": "assistant", "content": "ok"}], "empty": []}[shape]


def tool_calls(names) -> list[dict]:
    args = {"memory_search": '{"query": "tea"}', "remember": '{"fact": "tea"}', "get_time": "{}",
            "set_timer": '{"seconds": 60, "label": "t"}'}
    return [{"id": str(i), "type": "function", "function": {"name": n, "arguments": args[n]}} for i, n in enumerate(names)]


class Rig:
    """One wired shim with spies on ShimTools.run, Skills.run and the memory store, driven through ``chat``."""

    def __init__(self, wiring, mode, profile, make_fast, kit, monkeypatch, tools_cls=None):
        import ha_voice_shim.skills as skills_module
        self.ctxs = []
        real_dispatch = skills_module.dispatch

        def dispatch_spy(name, args, ctx):
            self.ctxs.append(ctx)
            return real_dispatch(name, args, ctx)
        monkeypatch.setattr(skills_module, "dispatch", dispatch_spy)
        cfg = IdentityConfig(mode=mode, device_profile=profile, degrade_on_non_adult=True)
        ledger = IdentityLedger()
        ledger.record(TEXT, CHILD, device="d")
        self.rt = IdentityRuntime(cfg, device="d", ledger=ledger, roles={"kid": Role.CHILD}, policy=Policy(0.5, 0.05))
        self.mem = SpyMemory()
        self.dispatched, self.skill_calls, self.offered = [], [], []
        self.fast = None
        if wiring != "fast_off":
            router = {"router_off": None, "router_llm": kit.FakeRouter(None),
                      "router_skill": kit.FakeRouter("ha_device", scores={"ha_device": 0.96, "timer": 0.02})}[wiring]
            self.fast = make_fast(router, memory=self.mem)
            self.fast.identity = self.rt
            if tools_cls is not None:  # the same tools, built from a mutated copy of skills.py
                real = self.fast.tools
                self.fast.tools = tools_cls(real.host.c.ha, real.host.timers, real.memory, user=real.user)
            real_run = self.fast.tools.run

            def spy(name, args, **kw):
                self.dispatched.append((name, kw.get("access", "MISSING")))
                return real_run(name, args, **kw)

            def skill_spy(skill, params, text, **kw):
                self.skill_calls.append((skill, kw))
                return SkillResult(True, skill, "done by the skill")
            monkeypatch.setattr(self.fast.tools, "run", spy)
            monkeypatch.setattr(self.fast.skills, "run", skill_spy)

    def clear(self):
        self.dispatched.clear(), self.skill_calls.clear(), self.offered.clear()
        self.mem.searches.clear(), self.mem.events.clear(), self.ctxs.clear()

    def chat(self, messages, model_calls):
        def upstream(req):
            self.offered.append(req)
            if len(self.offered) == 1 and model_calls:
                return {"choices": [{"message": {"content": "", "tool_calls": model_calls}}]}
            return {"choices": [{"message": {"content": "done"}}]}
        return chat({"messages": messages, "tools": [LIGHT, READ]}, upstream, "Q", self.fast,
                    identity=None if self.fast else self.rt)

    def drive(self, shape, model_calls):
        if shape == "follow_up_known":  # the turn the follow-up belongs to was seen first
            self.chat(messages_for("new_turn"), [])
            self.clear()
        return self.chat(messages_for(shape), model_calls)


def check_cell(rig, wiring, shape, caps, active):
    """The assertions of one matrix cell (also run on hand-built rigs by the seeded proofs below)."""
    skills, tools = expected_effects(wiring, shape, caps)
    assert len(rig.skill_calls) == skills, ("skill dispatches", rig.skill_calls)
    assert [n for n, _ in rig.dispatched] == tools, ("shim tool dispatches", rig.dispatched)
    for name, access in rig.dispatched:
        if active:
            assert access not in (None, "MISSING"), (name, "dispatched without the turn's access")
            assert access.caps == caps, (name, access.profile, access.caps, caps)
        else:
            assert access is None, (name, "identity off: no access object", access)
    if rig.offered:  # what the model was offered, at every step: an HA state-changing tool only if the tier may control devices
        assert len(rig.offered) == (2 if tools else 1), ("model requests", len(rig.offered))  # a tool result gets a second step
        for req in rig.offered:
            offered_ha = {t["function"]["name"] for t in req.get("tools", [])}
            assert ("intent__HassTurnOn" in offered_ha) == (Cap.DEVICE_CONTROL in caps), (offered_ha, caps)
    else:
        assert skills, "neither a skill nor the model answered"
    # the memory store sees the viewer the tier allows: the owner only for the full adult on the device itself
    user = OWNER if caps == ALL else "household"
    assert all(v.profile == user and v.guest is False and v.local is False for v in rig.mem.searches), rig.mem.searches
    private = active and Cap.HOSTED_MODELS not in caps
    child_tier = active and caps == CHILD_TIER_CAPS  # hand-written: child and unknown turns
    assert all(c.child is child_tier and c.guest is False for c in rig.ctxs), [(c.child, c.guest) for c in rig.ctxs]
    if child_tier and wiring != "fast_off":
        assert tools == CHILD_TIER_TOOLS, ("the child tier may run only", CHILD_TIER_TOOLS, tools)
    for e in rig.mem.events:
        assert e.said_by == user and e.visibility == ("person" if private else "household"), e
    assert len(rig.mem.searches) == tools.count("memory_search") and len(rig.mem.events) == tools.count("remember")


@pytest.mark.parametrize("wiring,mode,profile,shape", list(itertools.product(WIRINGS, MODES, DeviceProfile, SHAPES)))
def test_the_expected_dispatch_happens_with_exactly_the_access_the_shape_allows(
        wiring, mode, profile, shape, make_fast, kit, monkeypatch):
    rig = Rig(wiring, mode, profile, make_fast, kit, monkeypatch)
    caps = expected_caps(shape, mode, profile)
    _, tools = expected_effects(wiring, shape, caps)
    rig.drive(shape, tool_calls(tools))  # a model that names exactly the tools this tier may run
    check_cell(rig, wiring, shape, caps, is_active(mode, profile))
    if wiring in ("router_off", "router_llm"):
        assert tools and rig.dispatched, "a cell that dispatches nothing asserts nothing"  # no cell is vacuous


@pytest.mark.parametrize("wiring,mode,profile,shape", list(itertools.product(WIRINGS, MODES, DeviceProfile, SHAPES)))
def test_a_model_device_call_reaches_home_assistant_only_if_the_tier_may_control_devices(
        wiring, mode, profile, shape, make_fast, kit, monkeypatch):
    """The model names an HA state-changing tool: the reply carries the call only for a tier with device control (the
    post-model guard in ``chat``); this is where the fast_off cells assert something real about authority."""
    rig = Rig(wiring, mode, profile, make_fast, kit, monkeypatch)
    caps = expected_caps(shape, mode, profile)
    call = [{"id": "1", "type": "function", "function": {"name": "intent__HassTurnOn", "arguments": '{"name": "lamp"}'}}]
    if shape == "follow_up_known":
        rig.chat(messages_for("new_turn"), [])
        rig.clear()
    out = rig.chat(messages_for(shape), call)
    skills, _ = expected_effects(wiring, shape, caps)
    names = [c["function"]["name"] for c in out["message"].get("tool_calls") or []]
    if skills:  # a routed skill answered; the model was never asked
        assert names == [] and rig.offered == []
    else:
        assert rig.offered, "the model was asked"
        assert names == (["intent__HassTurnOn"] if Cap.DEVICE_CONTROL in caps else []), (names, caps)


@pytest.mark.parametrize("wiring,mode,profile", list(itertools.product(("router_off", "router_llm"), MODES, DeviceProfile)))
def test_a_model_naming_a_tool_beyond_the_tier_runs_nothing_of_the_shim(wiring, mode, profile, make_fast, kit, monkeypatch):
    rig = Rig(wiring, mode, profile, make_fast, kit, monkeypatch)
    caps = expected_caps("new_turn", mode, profile)
    rig.drive("new_turn", tool_calls(MODEL_ORDER))
    if all(not TOOL_CAP[n] & ~caps for n in MODEL_ORDER):
        assert [n for n, _ in rig.dispatched] == list(MODEL_ORDER)
    else:  # the call the tier lacks is neither offered nor run, and the mixed set is dropped: nothing of the shim runs
        assert rig.dispatched == [] and rig.mem.searches == [] and rig.mem.events == []


SKILL_CASES = [(m, p) for m in MODES for p in DeviceProfile
               if is_active(m, p) and Cap.DEVICE_CONTROL in expected_caps("new_turn", m, p)]


def test_the_routed_skill_cases_are_not_empty():
    assert len(SKILL_CASES) >= 4, SKILL_CASES  # an emptied list would let the strict xfail below vanish silently


@pytest.mark.parametrize("mode,profile", SKILL_CASES)
def test_a_routed_skill_runs_once_for_a_tier_with_device_control(mode, profile, make_fast, kit, monkeypatch):
    """The precondition of the xfail below, as an ordinary test: if FastPath.begin or the routing is deleted or broken
    this fails loudly instead of being absorbed as the expected failure."""
    rig = Rig("router_skill", mode, profile, make_fast, kit, monkeypatch)
    rig.drive("new_turn", [])
    assert [skill for skill, _ in rig.skill_calls] == ["ha_device"], rig.skill_calls


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#1: FastPath.begin calls Skills.run without the turn's access")
@pytest.mark.parametrize("mode,profile", SKILL_CASES)
def test_a_routed_skill_carries_the_turns_access(mode, profile, make_fast, kit, monkeypatch):
    rig = Rig("router_skill", mode, profile, make_fast, kit, monkeypatch)
    rig.drive("new_turn", [])
    if len(rig.skill_calls) != 1:
        pytest.fail(f"the rig is broken, not the expected failure: {rig.skill_calls}")  # not an AssertionError: never xfailed
    assert rig.skill_calls[0][1].get("access") is not None  # the only assertion that may fail as expected


def test_the_child_and_unknown_profiles_are_what_the_hand_written_table_says():
    assert PROFILES["child"] == CHILD_TIER_CAPS and PROFILES["unknown"] == CHILD_TIER_CAPS
    assert not CHILD_TIER_CAPS & (Cap.DEVICE_CONTROL | Cap.HOSTED_MODELS | Cap.MEMORY_READ | Cap.MEMORY_WRITE | Cap.WEB_EGRESS)


def test_a_bad_identity_config_refuses_startup():
    with pytest.raises(ValueError, match="identity.mode"):
        IdentityConfig.from_env({"SHIM_IDENTITY_MODE": "enforcing"})
    with pytest.raises(ValueError, match="identity.device_profile"):
        IdentityConfig.from_env({"SHIM_DEVICE_PROFILE": "kitchen"})


# ------------------------------------------------------------------ the cell checker fails on each seeded bug

class Acc:
    def __init__(self, caps):
        self.caps, self.profile = caps, "household"


def household_rig(**over):
    """A hand-built, correct cell for the shared device in enforce mode (household caps, every shim tool allowed)."""
    caps = PROFILES["household"]
    rig = type("Rig", (), {})()
    rig.skill_calls = []
    rig.ctxs = [types.SimpleNamespace(child=False, guest=False)]
    rig.dispatched = [(n, Acc(caps)) for n in MODEL_ORDER]
    rig.offered = [{"tools": [LIGHT, READ]}, {"tools": [LIGHT, READ]}]  # the model, then again after the tool results
    rig.mem = SpyMemory()
    rig.mem.searches.append(Viewer("household", local=False, guest=False))
    rig.mem.events.append(type("E", (), {"said_by": "household", "visibility": "person"})())  # private floor: person
    for k, v in over.items():
        setattr(rig, k, v)
    return rig


def test_the_cell_checker_fails_on_each_seeded_authority_bug():
    caps = PROFILES["household"]
    assert caps == expected_caps("new_turn", IdentityMode.ENFORCE, DeviceProfile.SHARED)
    check_cell(household_rig(), "router_llm", "new_turn", caps, True)  # the right cell passes

    def mem(viewer=None, event=None):
        m = SpyMemory()
        m.searches.append(viewer or Viewer("household"))
        m.events.append(event or type("E", (), {"said_by": "household", "visibility": "person"})())
        return m
    wide = Acc(ALL)
    seeds = {
        "access dropped (None)": {"dispatched": [(n, None) for n in MODEL_ORDER]},
        "call site forgot access=": {"dispatched": [(n, "MISSING") for n in MODEL_ORDER]},
        "follow-up ran at the device tier": {"dispatched": [(n, wide) for n in MODEL_ORDER]},
        "over-restricted (an empty tier)": {"dispatched": [(n, Acc(Cap.NONE)) for n in MODEL_ORDER]},
        "the model's tools never ran": {"dispatched": []},
        "a tool was skipped": {"dispatched": [(n, Acc(caps)) for n in MODEL_ORDER[1:]]},
        "memory viewer widened to the owner": {"mem": mem(Viewer("owner"))},
        "memory viewer local on a restricted tier": {"mem": mem(Viewer("household", local=True))},
        "memory viewer is a guest": {"mem": mem(Viewer("household", guest=True))},
        "a fact stored as the owner": {"mem": mem(event=type("E", (), {"said_by": "owner", "visibility": "person"})())},
        "a fact stored with the wrong visibility": {"mem": mem(event=type("E", (), {"said_by": "household", "visibility": "household"})())},
        "a skill ran that must not": {"skill_calls": [("ha_device", {})]},
        "no answer at all": {"offered": []},
        "no second step after the tool results": {"offered": [{"tools": [LIGHT, READ]}]},
    }
    for what, over in seeds.items():
        with pytest.raises(AssertionError):
            check_cell(household_rig(**over), "router_llm", "new_turn", caps, True)
        assert what
    # a state-changing HA tool offered to a tier that may not control devices
    child = PROFILES["child"]
    with pytest.raises(AssertionError):
        check_cell(household_rig(dispatched=[(n, Acc(child)) for n in ("get_time", "set_timer")],
                                 offered=[{"tools": [READ]}, {"tools": [READ, LIGHT]}],  # offered only at the second step
                                 mem=SpyMemory()), "router_llm", "new_turn", child, True)
    # a child-tier cell: the right one passes, and each of these seeded bugs fails it
    child_rig = dict(dispatched=[(n, Acc(child)) for n in CHILD_TIER_TOOLS], offered=[{"tools": [READ]}, {"tools": [READ]}],
                     mem=SpyMemory(), ctxs=[types.SimpleNamespace(child=True, guest=False)])
    check_cell(household_rig(**child_rig), "router_llm", "new_turn", child, True)
    for what, over in {"the child flag dropped": {"ctxs": [types.SimpleNamespace(child=False, guest=False)]},
                       "a household turn marked child": None,
                       "the child tier runs memory": {"dispatched": [(n, Acc(child)) for n in ("memory_search", "get_time", "set_timer")]}}.items():
        if over is None:
            with pytest.raises(AssertionError):
                check_cell(household_rig(ctxs=[types.SimpleNamespace(child=True, guest=False)]), "router_llm", "new_turn", caps, True)
            continue
        with pytest.raises(AssertionError):
            check_cell(household_rig(**{**child_rig, **over}), "router_llm", "new_turn", child, True)
        assert what
    # identity off must not carry an access object
    with pytest.raises(AssertionError):
        check_cell(household_rig(dispatched=[(n, Acc(ALL)) for n in MODEL_ORDER]), "router_llm", "new_turn", ALL, False)


# ------------------------------------------------------------------ source mutants the matrix must kill

def mutant_shim_tools(old: str, new: str, monkeypatch):
    """ShimTools built from skills.py with one line changed (compiled into a private module: nothing on disk changes)."""
    import ha_voice_shim.skills as skills
    source = open(skills.__file__).read()
    assert old in source, f"the mutation target moved: {old!r}"
    module = types.ModuleType("ha_voice_shim._mutant_skills")  # dataclasses look the module up in sys.modules
    module.__file__ = skills.__file__
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(source.replace(old, new, 1), skills.__file__, "exec"), module.__dict__)
    return module.ShimTools


VIEWER_MUTANTS = {
    "the memory viewer is the owner for every tier":
        ('user, child = access.person or "household", access.profile in ("child", "unknown")', 'user, child = "owner", False'),
    "a restricted tier reads memory as a local viewer":
        ("private = False  # a local viewer would read person-private memory", "pass  # a local viewer would read person-private memory"),
}


@pytest.mark.parametrize("what", sorted(VIEWER_MUTANTS))
def test_the_matrix_kills_a_viewer_widening_in_the_shim_tools(what, make_fast, kit, monkeypatch):
    """The unmutated tools pass the cell; a copy of skills.py with the viewer widened fails the same cell (shared device,
    household tier: the memory tools run, so the viewer the store sees is recorded and checked)."""
    mode, profile, shape = IdentityMode.LEARN, DeviceProfile.SHARED, "new_turn"
    caps = expected_caps(shape, mode, profile)
    _, tools = expected_effects("router_llm", shape, caps)
    assert "memory_search" in tools and "remember" in tools
    clean = Rig("router_llm", mode, profile, make_fast, kit, monkeypatch)
    clean.drive(shape, tool_calls(tools))
    check_cell(clean, "router_llm", shape, caps, True)
    mutant = Rig("router_llm", mode, profile, make_fast, kit, monkeypatch, tools_cls=mutant_shim_tools(*VIEWER_MUTANTS[what], monkeypatch))
    mutant.drive(shape, tool_calls(tools))
    with pytest.raises(AssertionError):
        check_cell(mutant, "router_llm", shape, caps, True)
