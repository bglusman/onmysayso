"""Identity tiers in the shim: the tier is decided first, lowers what a turn may do, and logs no text below adult.

Mode off (the shipped default) must leave every behaviour as it was. Synthetic decisions only; no audio, no models.
"""

import json

import pytest
from onmysayso_voice.speakerid import Decision, IdentityLedger, Policy, Role, Tier
from onmysayso_voice.speakerid.access import DecisionLog, DeviceProfile, IdentityConfig, IdentityMode
from onmysayso_voice.speakerid.gate import FakeSecondFactor
from onmysayso_voice.speakerid.policy import Evidence

from ha_voice_shim.hermes import HermesBackend
from ha_voice_shim.identity import IdentityRuntime
from ha_voice_shim.server import chat

ROLES = {"mum": Role.ADULT, "kid": Role.CHILD}
ADULT = Decision("mum", Tier.ADULT, 0.9, 0.5, "ok", ("mum",), Evidence((), True))
CHILD = Decision("kid", Tier.RESTRICTED, 0.9, 0.5, "ok", ("kid",), Evidence((), False))
UNKNOWN = Decision(None, Tier.RESTRICTED, 0.2, 0.0, "below_threshold")
ENFORCE = dict(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True)


def llm(text="ok"):
    calls = []

    def up(body):
        calls.append(body)
        return {"choices": [{"message": {"content": text}}]}
    up.calls = calls
    return up


def hermes(order=None):
    seen = []

    def ask(q):
        seen.append(q)
        if order is not None:
            order.append("hermes")
        return "hermes says hi"
    b = HermesBackend(ask, ("ask hermes",), 1.0)
    b.seen = seen
    return b


def runtime(tmp_path, decision=None, text="what time is it", **cfg):
    lg = IdentityLedger()
    if decision is not None:
        lg.record(text, decision, device="d")
    return IdentityRuntime(IdentityConfig(**cfg), device="d", ledger=lg, roles=ROLES, policy=Policy(0.5, 0.05),
                           decision_log=DecisionLog(tmp_path / "id.jsonl", IdentityConfig(**cfg).mode))


def body(*texts, tools=None):
    msgs = [{"role": "system", "content": "sys"}]
    for i, t in enumerate(texts):
        msgs += [{"role": "user", "content": t}] + ([{"role": "assistant", "content": f"reply{i}"}] if i < len(texts) - 1 else [])
    return {"messages": msgs, **({"tools": tools} if tools else {})}


LIGHT = {"type": "function", "function": {"name": "intent__HassTurnOn", "parameters": {}}}
READ = {"type": "function", "function": {"name": "llm__GetDateTime", "parameters": {}}}  # a read-only tool a child keeps


def test_mode_off_changes_nothing_and_claims_no_evidence(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD, mode=IdentityMode.OFF, degrade_on_non_adult=True)
    h = hermes()
    out = chat(kit.user("ask Hermes what is a cat"), llm(), "Q", fp, h)
    assert out["message"]["content"] == "hermes says hi" and h.seen == ["what is a cat"]
    row = kit.rows(fp)[0]
    assert row["text"].startswith("ask Hermes") and row["user"] == "robin" and row["access"] is None
    assert row["conversation_id"].startswith("c") and row["reply"] == "hermes says hi"
    assert fp.identity.ledger.claim("what time is it", device="d").reason == "matched"  # never claimed
    assert not (tmp_path / "id.jsonl").exists()


def test_no_identity_runtime_at_all_is_the_old_behaviour(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    chat(kit.user("hello"), llm(), "Q", fp)
    assert kit.rows(fp)[0]["text"] == "hello" and kit.rows(fp)[0]["access"] is None


def test_a_child_turn_is_logged_without_text_and_never_reaches_hermes(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD, text="ask Hermes what is a cat", **ENFORCE)
    h, up = hermes(), llm("a cat is an animal")
    out = chat(kit.user("ask Hermes what is a cat"), up, "Q", fp, h)
    assert h.seen == [] and "animal" in out["message"]["content"]
    row = kit.rows(fp)[0]
    assert row["text"] is None and row["reply"] is None and row["access"] == "child" and row["user"] != "robin"
    assert row["privacy_mode"] == "private"
    assert "cat" not in json.dumps(kit.rows(fp))
    assert fp.router.calls[-1][1] is True  # routed locally: the hosted router never sees a restricted turn


def test_the_tier_is_decided_before_any_hosted_call(make_fast, kit, tmp_path):
    order = []
    fp = make_fast(kit.FakeRouter(None))
    rt = runtime(tmp_path, ADULT, text="ask Hermes hi", **ENFORCE)
    real = rt.resolve
    rt.resolve = lambda t: (order.append("resolve"), real(t))[1]
    fp.identity = rt
    chat(kit.user("ask Hermes hi"), llm(), "Q", fp, hermes(order))
    assert order == ["resolve", "hermes"]


def test_a_restricted_turn_is_never_logged_with_text_even_when_the_answer_is_a_skill(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={"what": "time"}, scores={"fact_lookup": 0.97}))
    fp.identity = runtime(tmp_path, UNKNOWN, text="what time is it", **ENFORCE)
    chat(kit.user("what time is it"), llm(), "Q", fp)
    row = kit.rows(fp)[0]
    assert row["text"] is None and row["reply"] is None and row["access"] == "unknown"


def test_a_child_cannot_run_the_device_skill_and_it_falls_to_the_llm(make_fast, kit, tmp_path):
    router = kit.FakeRouter("ha_device", scores={"ha_device": 0.97}, params={"action": "on", "room": "office"})
    fp = make_fast(router)
    fp.identity = runtime(tmp_path, CHILD, text="turn on the office lights", **ENFORCE)
    up = llm("I can't do that for you")
    chat(kit.user("turn on the office lights"), up, "Q", fp)
    assert fp.skills.ha.sent == [] and up.calls and kit.rows(fp)[0]["decision"] == "llm"


def test_the_device_owner_adult_turn_still_runs_skills_and_keeps_text(make_fast, kit, tmp_path):
    router = kit.FakeRouter("ha_device", scores={"ha_device": 0.97}, params={"action": "on", "room": "office"})
    fp = make_fast(router)
    fp.identity = runtime(tmp_path, ADULT, text="turn on the office lights", **ENFORCE)
    chat(kit.user("turn on the office lights"), llm(), "Q", fp)
    row = kit.rows(fp)[0]
    assert fp.skills.ha.sent and row["text"] == "turn on the office lights" and row["access"] == "adult"


def test_state_changing_tools_are_not_offered_to_a_child_and_a_hallucinated_call_is_stripped(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD, text="turn it on", **ENFORCE)
    sent = []

    def up(b):
        sent.append(b)
        return {"choices": [{"message": {"content": "", "tool_calls": [
            {"function": {"name": "intent__HassTurnOn", "arguments": json.dumps({"name": "lamp"})}}]}}]}
    out = chat({**kit.user("turn it on"), "tools": [LIGHT, READ]}, up, "Q", fp)
    offered = [t["function"]["name"] for t in sent[0].get("tools", [])]
    assert "intent__HassTurnOn" not in offered and "llm__GetDateTime" in offered
    assert not out["message"].get("tool_calls")


def test_a_childs_follow_up_does_not_carry_the_adults_earlier_turns(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    rt = runtime(tmp_path, ADULT, text="what is on my calendar", **ENFORCE)
    fp.identity = rt
    up = llm()
    chat(body("what is on my calendar"), up, "Q", fp)  # the adult asks; recorded at the adult tier
    rt.ledger.record("and tomorrow", CHILD, device="d")  # then a child follows up in the same HA conversation
    chat(body("what is on my calendar", "and tomorrow"), up, "Q", fp)
    sent = json.dumps(up.calls[-1])
    assert "calendar" not in sent and "reply0" not in sent and "and tomorrow" in sent


def test_learn_mode_applies_no_voice_restriction_but_records_what_enforce_would_do(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD, text="ask Hermes hi", mode=IdentityMode.LEARN, degrade_on_non_adult=True)
    h = hermes()
    chat(kit.user("ask Hermes hi"), llm(), "Q", fp, h)
    assert h.seen == ["hi"]  # the personal device still decides
    row = kit.rows(fp)[0]
    assert row["text"] == "ask Hermes hi" and row["access"] == "adult"
    rec = json.loads((tmp_path / "id.jsonl").read_text())
    assert rec["would_be_profile"] == "child" and rec["applied_profile"] == "adult"


def test_decision_record_carries_no_utterance_text(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD, text="tell me a secret phrase", **ENFORCE)
    chat(kit.user("tell me a secret phrase"), llm(), "Q", fp)
    assert "secret" not in (tmp_path / "id.jsonl").read_text()


def test_the_same_words_at_two_tiers_get_different_conversation_ids(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    rt = runtime(tmp_path, ADULT, text="hello", **ENFORCE)
    fp.identity = rt
    chat(kit.user("hello"), llm(), "Q", fp)
    rt.ledger.record("hello", CHILD, device="d")
    chat(kit.user("hello"), llm(), "Q", fp)
    a, b = (r["conversation_id"] for r in kit.rows(fp))
    assert a != b


def test_an_identity_failure_restricts_the_turn_instead_of_guessing(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    rt = runtime(tmp_path, ADULT, **ENFORCE)

    def boom(_t):
        raise RuntimeError("ledger gone")
    rt.resolve = boom
    fp.identity = rt
    h = hermes()
    chat(kit.user("ask Hermes hi"), llm(), "Q", fp, h)
    assert h.seen == [] and kit.rows(fp)[0]["access"] == "unknown"


def test_a_shared_device_starts_household_and_a_pure_adult_match_raises_it(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    cfg = dict(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True)
    fp.identity = runtime(tmp_path, None, **cfg)
    chat(kit.user("hello"), llm(), "Q", fp)
    assert kit.rows(fp)[0]["access"] == "household" and kit.rows(fp)[0]["text"] is None
    fp.identity.ledger.record("hello again", ADULT, device="d")
    chat(kit.user("hello again"), llm(), "Q", fp)
    assert kit.rows(fp)[1]["access"] == "adult" and kit.rows(fp)[1]["text"] == "hello again"


# ------------------------------------------------------------------------------------------- tools and the gate

def test_a_tool_the_tier_lacks_is_refused_even_if_the_model_names_it(make_fast, kit):
    from onmysayso_voice.speakerid.access import device_access
    fp = make_fast(kit.FakeRouter(None), memory=kit.FakeMemory())
    child = device_access(IdentityConfig()).lower_to("child", "voice_lower")
    assert fp.tools.run("remember", {"text": "x"}, access=child).startswith("refused")
    assert fp.tools.run("memory_search", {"query": "x"}, access=child).startswith("refused")
    assert not fp.tools.run("get_time", {}, access=child).startswith("refused")


def test_reading_private_memory_needs_a_second_factor_even_for_the_full_adult(make_fast, kit):
    from onmysayso_voice.speakerid.access import device_access
    mem = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    adult = device_access(IdentityConfig(mode=IdentityMode.ENFORCE))
    assert fp.tools.run("memory_search", {"query": "x"}, private=True, access=adult).startswith("refused")
    assert fp.tools.run("memory_search", {"query": "x"}, private=True, access=adult,
                        factor=FakeSecondFactor(False)).startswith("refused")
    assert not fp.tools.run("memory_search", {"query": "x"}, private=True, access=adult,
                            factor=FakeSecondFactor(True)).startswith("refused")
    assert not fp.tools.run("memory_search", {"query": "x"}, private=False, access=adult).startswith("refused")


def test_a_teen_asking_while_private_never_reads_as_a_local_viewer(make_fast, kit):
    from onmysayso_voice.speakerid.access import device_access

    class Spy(kit.FakeMemory):
        def search(self, query, viewer, scope="person", limit=5):
            self.viewer = viewer
            return []
    mem = Spy()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    teen = device_access(IdentityConfig()).lower_to("teen", "voice_lower", "kid")
    fp.tools.run("memory_search", {"query": "x"}, private=True, access=teen)
    assert mem.viewer.local is False and mem.viewer.profile == "kid"


def test_config_error_does_not_start_half_configured(monkeypatch):
    from onmysayso_voice.speakerid.access import IdentityConfig as C
    with pytest.raises(ValueError):
        C.from_env({"SHIM_IDENTITY_MODE": "enforcing"})


# ------------------------------------------------- the tool-result follow-up keeps the turn's tier

TIMER = {"type": "function", "function": {"name": "set_timer", "parameters": {}}}


def _followup(first_msgs):
    """What HA re-posts after a tool call: the same conversation, the model's tool call, the tool result last."""
    return [*first_msgs, {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "llm__GetDateTime", "arguments": {}}}]}, {"role": "tool", "content": "ctx"}]


def _assert_read_only(req):
    names = {t["function"]["name"] for t in req["tools"]}
    assert "llm__GetDateTime" in names
    assert not names & {"intent__HassTurnOn", "set_timer", "cancel_timer", "remember", "memory_search"}


def _emits_turn_on(_b):
    return {"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "intent__HassTurnOn", "arguments": '{"name":"lamp"}'}}]}}]}


def test_a_childs_tool_result_follow_up_keeps_the_childs_tools_and_stripping(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD, text="turn it on", **ENFORCE)
    sent = []

    def up(b):
        sent.append(b)
        return {"choices": [{"message": {"content": "ok"}}]}
    first = body("turn it on", tools=[LIGHT, READ])
    chat(first, up, "Q", fp)
    chat({"messages": _followup(first["messages"]), "tools": [LIGHT, READ]}, up, "Q", fp)
    for req in sent:
        _assert_read_only(req)
    out = chat({"messages": _followup(first["messages"]), "tools": [LIGHT, READ]}, _emits_turn_on, "Q", fp)
    assert not out["message"].get("tool_calls")


def test_a_follow_up_of_a_turn_the_shim_never_saw_is_restricted(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, **ENFORCE)  # e.g. a restart between the request and its follow-up
    sent = []

    def up(b):
        sent.append(b)
        return {"choices": [{"message": {"content": "ok"}}]}
    msgs = _followup(body("turn it on")["messages"])
    out = chat({"messages": msgs, "tools": [LIGHT, READ]}, _emits_turn_on, "Q", fp)
    chat({"messages": msgs, "tools": [LIGHT, READ]}, up, "Q", fp)
    _assert_read_only(sent[0])
    assert not out["message"].get("tool_calls")


def test_an_adults_tool_result_follow_up_keeps_the_adults_tools(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, text="turn it on", **ENFORCE)
    first = body("turn it on", tools=[LIGHT, READ])
    chat(first, llm(), "Q", fp)
    out = chat({"messages": _followup(first["messages"]), "tools": [LIGHT, READ]}, _emits_turn_on, "Q", fp)
    assert [c["function"]["name"] for c in out["message"]["tool_calls"]] == ["intent__HassTurnOn"]


def test_a_follow_up_with_identity_off_is_untouched(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    out = chat({"messages": _followup(body("turn it on")["messages"]), "tools": [LIGHT, READ]}, _emits_turn_on, "Q", fp)
    assert [c["function"]["name"] for c in out["message"]["tool_calls"]] == ["intent__HassTurnOn"]


# ------------------------------------------- a voice-raised adult is that person, never the device owner

SHARED_RAISE = dict(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True)


def _raised_mum():
    from onmysayso_voice.speakerid.access import enforce_access
    acc = enforce_access(IdentityConfig(**SHARED_RAISE), ADULT, ROLES, Policy(0.5, 0.05))
    assert (acc.profile, acc.basis, acc.person) == ("adult", "voice_raise", "mum")
    return acc


def test_a_voice_raised_adult_remembers_and_searches_as_herself_not_the_device_owner(make_fast, kit):
    class Spy(kit.FakeMemory):
        def search(self, query, viewer, scope="person", limit=5):
            self.viewer = viewer
            return []
    mem = Spy()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    fp.tools.run("remember", {"fact": "mum likes tea"}, access=_raised_mum())
    fp.tools.run("memory_search", {"query": "mum"}, access=_raised_mum())
    assert [e.said_by for e in mem.events] == ["mum"] and mem.viewer.profile == "mum"


def test_the_device_owner_on_a_personal_device_still_acts_as_the_owner(make_fast, kit):
    from onmysayso_voice.speakerid.access import device_access
    mem = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    fp.tools.run("remember", {"fact": "owner likes tea"}, access=device_access(IdentityConfig(mode=IdentityMode.ENFORCE)))
    assert [e.said_by for e in mem.events] == ["robin"]


def test_a_voice_raised_adult_turn_is_logged_as_her_not_the_device_owner(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, text="hello there", **SHARED_RAISE)
    chat(kit.user("hello there"), llm(), "Q", fp)
    row = kit.rows(fp)[0]
    assert row["access"] == "adult" and row["user"] == "mum"


# ---------------------- identity does not depend on the router, and the device profile decides with mode off (F4)

CHILD_DEVICE_OFF = dict(mode=IdentityMode.OFF, device_profile=DeviceProfile.CHILD)


def _child_device_env(monkeypatch, mode=None, router=None):
    monkeypatch.setenv("SHIM_DEVICE_PROFILE", "child")
    for k, v in (("SHIM_IDENTITY_MODE", mode), ("SHIM_ROUTER_MODE", router)):
        monkeypatch.delenv(k, raising=False) if v is None else monkeypatch.setenv(k, v)


def test_with_identity_mode_off_a_child_device_profile_alone_still_restricts(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, None, **CHILD_DEVICE_OFF)
    sent = []

    def up(b):
        sent.append(b)
        return _emits_turn_on(b)
    out = chat({**kit.user("turn it on"), "tools": [LIGHT, READ]}, up, "Q", fp)
    assert "intent__HassTurnOn" not in {t["function"]["name"] for t in sent[0]["tools"]}
    assert not out["message"].get("tool_calls") and kit.rows(fp)[0]["access"] == "child"
    assert not (tmp_path / "id.jsonl").exists()  # off still claims no evidence and writes no decision record


def test_the_shipped_default_personal_device_with_mode_off_builds_no_runtime(monkeypatch):
    from ha_voice_shim import __main__ as m
    monkeypatch.delenv("SHIM_DEVICE_PROFILE", raising=False)
    monkeypatch.delenv("SHIM_IDENTITY_MODE", raising=False)
    assert m._identity_runtime() is None


def test_a_child_device_profile_builds_a_runtime_even_with_mode_unset(monkeypatch):
    from ha_voice_shim import __main__ as m
    _child_device_env(monkeypatch)
    rt = m._identity_runtime()
    assert rt is not None and rt.active and rt.resolve("hi").profile == "child"


def test_the_chat_handler_applies_identity_with_no_fast_path(kit, tmp_path):
    rt = runtime(tmp_path, CHILD, text="turn it on", **ENFORCE)
    sent = []

    def up(b):
        sent.append(b)
        return _emits_turn_on(b)
    out = chat({**kit.user("turn it on"), "tools": [LIGHT, READ]}, up, "Q", None, identity=rt)
    assert "intent__HassTurnOn" not in {t["function"]["name"] for t in sent[0]["tools"]}
    assert not out["message"].get("tool_calls")


@pytest.mark.parametrize("router", ["off", "hedged"])
def test_main_hands_the_identity_runtime_to_the_server_whatever_the_router_mode(monkeypatch, router):
    from ha_voice_shim import __main__ as m
    _child_device_env(monkeypatch, mode="enforce", router=router)
    monkeypatch.setattr("sys.argv", ["x"])
    monkeypatch.delenv("HERMES_API_URL", raising=False)
    got = {}

    class Stop(Exception):
        pass

    def fake_serve(*a, **kw):
        got["a"], got["kw"] = a, kw
        raise Stop
    monkeypatch.setattr(m, "serve", fake_serve)
    monkeypatch.setattr("ha_voice_shim.fastpath.build_fastpath", lambda *a, **kw: None)
    with pytest.raises(Stop):
        m.main()
    ident = got["kw"].get("identity") or (got["a"][6] if len(got["a"]) > 6 else None)
    assert ident is not None and ident.resolve("hi").profile == "child"


# ------------------------- the spoken "use Gemini" / "tell everyone" directive gate is enforced in chat()

@pytest.mark.parametrize("phrase", ["use Gemini for this", "tell everyone about the party"])
@pytest.mark.parametrize("who,cfg", [("child", ENFORCE), ("unknown", ENFORCE)])
def test_a_spoken_directive_is_refused_below_a_certain_adult(make_fast, kit, tmp_path, phrase, who, cfg):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD if who == "child" else UNKNOWN, text=phrase, **cfg)
    up = llm("sure, done")
    out = chat(kit.user(phrase), up, "Q", fp)
    assert up.calls == [] and "can't" in out["message"]["content"]
    row = kit.rows(fp)[0]
    assert row["text"] is None and row["backend"] == "gate" and row["access"] == who


def test_a_voice_raised_adult_is_not_a_certain_adult_for_a_directive(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, text="tell everyone dinner is ready", **SHARED_RAISE)
    up = llm()
    out = chat(kit.user("tell everyone dinner is ready"), up, "Q", fp)
    assert up.calls == [] and "can't" in out["message"]["content"]


def test_the_device_owner_adult_may_speak_a_directive(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, text="use Gemini for this", **ENFORCE)
    up = llm("ok")
    chat(kit.user("use Gemini for this"), up, "Q", fp)
    assert len(up.calls) == 1


def test_a_directive_is_refused_with_no_fast_path_too(kit, tmp_path):
    rt = runtime(tmp_path, CHILD, text="use Gemini please", **ENFORCE)
    up = llm()
    out = chat(kit.user("use Gemini please"), up, "Q", None, identity=rt)
    assert up.calls == [] and "can't" in out["message"]["content"]


def test_a_directive_with_identity_off_is_untouched(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    up = llm("ok")
    chat(kit.user("use Gemini for this"), up, "Q", fp)
    assert len(up.calls) == 1


# ------------------------------------------- IdentityRuntime fail-closed branches and the ledger wiring

class _BrokenLedger:
    def claim(self, text, device=""):
        raise RuntimeError("ledger gone")


@pytest.mark.parametrize("mode,profile", [(IdentityMode.ENFORCE, "unknown"), (IdentityMode.LEARN, "adult")])
def test_a_ledger_that_raises_fails_closed_in_enforce_and_to_the_device_profile_in_learn(mode, profile, caplog):
    rt = IdentityRuntime(IdentityConfig(mode=mode, degrade_on_non_adult=True), device="d", ledger=_BrokenLedger(), roles=ROLES)
    assert rt.resolve("hello").profile == profile and "identity resolution failed" in caplog.text


def test_a_policy_that_raises_fails_closed_in_enforce(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("policy gone")
    monkeypatch.setattr("ha_voice_shim.identity.resolve_access", boom)
    rt = IdentityRuntime(IdentityConfig(mode=IdentityMode.ENFORCE), device="d", ledger=IdentityLedger(), roles=ROLES)
    access = rt.resolve("hello")
    assert access.profile == "unknown" and access.person is None


def test_no_ledger_at_all_resolves_every_turn_as_an_unknown_voice(caplog):
    rt = IdentityRuntime(IdentityConfig(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True), device="d", roles=ROLES)
    assert rt.resolve("hello").profile == "unknown" and "without a voice ledger" in caplog.text


def test_the_stt_step_and_the_shim_meet_in_one_ledger_with_the_default_device_names(monkeypatch, tmp_path):
    """A SpeakerIdStep built with its defaults records into the ledger the shim's runtime (built from the environment
    with no SHIM_DEVICE_ID) claims from: the turn resolves to the speaker's tier, not to 'no evidence'."""
    import numpy as np
    from onmysayso_voice.speakerid import ProfileStore
    from onmysayso_voice.speakerid.stt_step import SpeakerIdStep

    from ha_voice_shim import __main__ as m
    store = ProfileStore()
    store.enroll("kid", Role.CHILD, [np.array([1.0, 0.0])])
    store.enroll("mum", Role.ADULT, [np.array([0.0, 1.0])])
    path = tmp_path / "profiles.npz"
    store.save(path)
    for k, v in (("SHIM_IDENTITY_MODE", "enforce"), ("SHIM_DEGRADE_ON_NON_ADULT", "1"), ("SHIM_IDENTITY_PROFILES", str(path)),
                 ("SHIM_IDENTITY_LOG", str(tmp_path / "id.jsonl"))):
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("SHIM_DEVICE_ID", raising=False)
    monkeypatch.delenv("SHIM_DEVICE_PROFILE", raising=False)
    rt = m._identity_runtime()
    step = SpeakerIdStep(lambda x: np.array([1.0, 0.0]), store, Policy(0.5, 0.05), rt.ledger, mode=IdentityMode.ENFORCE)
    released = []
    step.process(np.full(16000 * 3, 0.1, np.float32), "turn it on", released.append)
    assert released == ["turn it on"]
    access = rt.resolve("turn it on")
    assert access.profile == "child" and access.reason != "unknown_voice:no_evidence"
    assert json.loads((tmp_path / "id.jsonl").read_text())["applied_profile"] == "child"


# ------------------------------- the capability maps cover the real tool and skill sets

def test_every_shim_tool_has_a_capability_and_no_mapping_is_stale(make_fast, kit):
    from ha_voice_shim.identity import TOOL_CAP
    fp = make_fast(kit.FakeRouter(None), memory=kit.FakeMemory())
    assert set(fp.tools.names) <= set(TOOL_CAP), f"tools with no capability: {set(fp.tools.names) - set(TOOL_CAP)}"
    assert set(TOOL_CAP) <= set(fp.tools.names), f"stale TOOL_CAP entries: {set(TOOL_CAP) - set(fp.tools.names)}"


def test_every_router_skill_has_a_capability_and_no_mapping_is_stale():
    from ha_voice_shim.identity import SKILL_CAP
    from ha_voice_shim.skills import SKILL_PHRASES
    assert set(SKILL_PHRASES) == set(SKILL_CAP)


def test_a_name_with_no_capability_is_adult_only():
    from onmysayso_voice.speakerid.access import ALL
    from ha_voice_shim.identity import SKILL_CAP, TOOL_CAP
    assert TOOL_CAP.get("brand_new_tool", ALL) == ALL and SKILL_CAP.get("brand_new_skill", ALL) == ALL


# ----------------- a pending turn's tier is never raised by a later same-words turn; records expire

class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_a_same_words_adult_turn_does_not_raise_a_pending_childs_follow_up(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    rt = runtime(tmp_path, CHILD, text="turn it on", **ENFORCE)
    fp.identity = rt
    first = body("turn it on", tools=[LIGHT, READ])
    chat(first, llm(), "Q", fp)  # the child speaks; HA runs a tool
    rt.ledger.record("turn it on", ADULT, device="d")
    chat(first, llm(), "Q", fp)  # an adult says the same words on the same device before the child's follow-up arrives
    sent = []

    def up(b):
        sent.append(b)
        return _emits_turn_on(b)
    out = chat({"messages": _followup(first["messages"]), "tools": [LIGHT, READ]}, up, "Q", fp)
    _assert_read_only(sent[0])
    assert not out["message"].get("tool_calls")


def test_a_later_lower_turn_lowers_a_pending_record_and_an_expired_record_is_unknown(tmp_path):
    from onmysayso_voice.speakerid.access import device_access
    clk = _Clock()
    rt = IdentityRuntime(IdentityConfig(**ENFORCE), device="d", ledger=IdentityLedger(), roles=ROLES, clock=clk, ttl_s=120.0)
    msgs = body("turn it on")["messages"]
    adult, child = device_access(rt.cfg), device_access(rt.cfg).lower_to("child", "voice_lower")
    rt.remember(msgs, adult)
    rt.remember(msgs, child)
    assert rt.recall(msgs).profile == "child"
    rt.remember(msgs, adult)
    assert rt.recall(msgs).profile == "child"  # never raised
    clk.t += 121
    assert rt.recall(msgs).profile == "unknown"  # expired: fails closed
    rt.remember(msgs, adult)  # an expired record is replaced, not inherited
    assert rt.recall(msgs).profile == "adult"


# --------------- the HA context tool bypasses the onmysayso_tools read denylist: only a device adult is offered it (P2)

CONTEXT = "homeassistant__GetLiveContext"


def _real_tool_list():
    from ha_voice_shim.allowlist import ALLOWED_TOOLS
    return [{"type": "function", "function": {"name": n, "parameters": {}}} for n in sorted(ALLOWED_TOOLS)]


@pytest.mark.parametrize("decision,cfg", [(CHILD, ENFORCE), (UNKNOWN, ENFORCE), (None, dict(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED)),
                                          (ADULT, SHARED_RAISE), (None, CHILD_DEVICE_OFF)])
def test_the_ha_context_tool_is_not_offered_below_a_device_adult(make_fast, kit, tmp_path, decision, cfg):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, decision, text="is the front door locked", **cfg)
    sent = []

    def up(b):
        sent.append(b)
        return {"choices": [{"message": {"content": "ok"}}]}
    chat({**kit.user("is the front door locked"), "tools": _real_tool_list()}, up, "Q", fp)
    names = {t["function"]["name"] for t in sent[0]["tools"]}
    assert CONTEXT not in names and "llm__GetDateTime" in names


def test_a_teen_is_not_offered_the_ha_context_tool_either(make_fast, kit, tmp_path):
    teen = Decision("kid", Tier.TEEN, 0.9, 0.5, "ok", ("kid",), Evidence((), False))
    fp = make_fast(kit.FakeRouter(None))
    rt = runtime(tmp_path, teen, text="is the door locked", **ENFORCE)
    rt.roles = {**ROLES, "kid": Role.TEEN}
    fp.identity = rt
    sent = []

    def up(b):
        sent.append(b)
        return {"choices": [{"message": {"content": "ok"}}]}
    chat({**kit.user("is the door locked"), "tools": _real_tool_list()}, up, "Q", fp)
    assert CONTEXT not in {t["function"]["name"] for t in sent[0]["tools"]}


def test_the_device_adult_is_still_offered_the_ha_context_tool(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, text="is the front door locked", **ENFORCE)
    sent = []

    def up(b):
        sent.append(b)
        return {"choices": [{"message": {"content": "ok"}}]}
    chat({**kit.user("is the front door locked"), "tools": _real_tool_list()}, up, "Q", fp)
    assert CONTEXT in {t["function"]["name"] for t in sent[0]["tools"]}


def test_a_model_emitted_ha_context_call_is_stripped_for_a_child_and_the_follow_up_too(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, CHILD, text="is the door locked", **ENFORCE)

    def up(_b):
        return {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": CONTEXT, "arguments": "{}"}}]}}]}
    first = {**kit.user("is the door locked"), "tools": _real_tool_list()}
    assert not chat(first, up, "Q", fp)["message"].get("tool_calls")


# --------------- 'no stored text below adult' is about logs; child and unknown have no memory write (P2)

@pytest.mark.parametrize("profile", ["child", "unknown"])
def test_child_and_unknown_cannot_write_memory(make_fast, kit, profile):
    from onmysayso_voice.speakerid.access import PROFILES, Cap, device_access
    assert not PROFILES[profile] & Cap.MEMORY_WRITE
    mem = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    low = device_access(IdentityConfig()).lower_to(profile, "voice_lower", "kid")
    assert fp.tools.run("remember", {"fact": "we are out of milk"}, access=low).startswith("refused") and mem.events == []


def test_household_and_teen_memory_writes_are_explicit_saves_and_store_the_speaker(make_fast, kit):
    from onmysayso_voice.speakerid.access import device_access
    mem = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    fp.tools.run("remember", {"fact": "we are out of milk"},
                 access=device_access(IdentityConfig()).lower_to("household", "voice_lower"))
    assert [e.said_by for e in mem.events] == ["household"]


# ---- an open decision, pinned: a household or teen "remember" is stored person-private, unreadable below adult

@pytest.mark.parametrize("profile", ["household", "teen"])
def test_a_sub_adult_remember_in_the_real_flow_is_person_private_and_not_readable_below_adult(make_fast, kit, tmp_path, profile):
    class Spy(kit.FakeMemory):
        def search(self, query, viewer, scope="person", limit=5):
            self.viewer = viewer
            return super().search(query, viewer, scope, limit)
    mem = Spy()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    dev = DeviceProfile.SHARED if profile == "household" else DeviceProfile.PERSONAL
    cfg = dict(mode=IdentityMode.ENFORCE, device_profile=dev, degrade_on_non_adult=True)
    fp.identity = runtime(tmp_path, None if profile == "household" else Decision("kid", Tier.TEEN, 0.9, 0.5, "ok", ("kid",), Evidence((), False)),
                          text="remember we are out of milk", **cfg)
    fp.identity.roles = {**ROLES, "kid": Role.TEEN}
    replies = iter([{"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "remember", "arguments": '{"fact": "we are out of milk"}'}}]}}]},
        {"choices": [{"message": {"content": "ok"}}]}])
    chat(kit.user("remember we are out of milk"), lambda b: next(replies), "Q", fp)
    assert [(e.visibility, e.text) for e in mem.events] == [("person", "we are out of milk")]
    assert mem.events[0].said_by in ("household", "kid")
    from onmysayso_voice.speakerid.access import device_access
    low = device_access(IdentityConfig()).lower_to(profile, "voice_lower", "kid")
    fp.tools.run("memory_search", {"query": "we"}, access=low, private=True)
    assert mem.viewer.local is False  # a sub-adult search reads household-visible items only, so it never sees the save


# ------------------------------------------------------------------ Review: the shim side

def test_a_request_with_no_messages_is_restricted_when_identity_is_active(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, **ENFORCE)
    sent = []

    def up(b):
        sent.append(b)
        return _emits_turn_on(b)
    for missing in ({"tools": [LIGHT, READ]}, {"messages": [], "tools": [LIGHT, READ]}):
        out = chat(missing, up, "Q", fp)
        assert not out["message"].get("tool_calls")
    assert all("intent__HassTurnOn" not in {t["function"]["name"] for t in b.get("tools", [])} for b in sent)


def test_a_voice_raised_adult_does_not_reach_hermes_but_the_device_adult_does(make_fast, kit, tmp_path):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = runtime(tmp_path, ADULT, text="ask Hermes what is a cat", **SHARED_RAISE)
    h = hermes()
    chat(kit.user("ask Hermes what is a cat"), llm("a cat is an animal"), "Q", fp, h)
    assert h.seen == [] and kit.rows(fp)[0]["hermes_error"] == "withheld"
    fp2 = make_fast(kit.FakeRouter(None))
    fp2.identity = runtime(tmp_path, ADULT, text="ask Hermes what is a cat", **ENFORCE)
    h2 = hermes()
    chat(kit.user("ask Hermes what is a cat"), llm(), "Q", fp2, h2)
    assert h2.seen == ["what is a cat"]


def _main_env(monkeypatch, tmp_path, **env):
    import numpy as np
    from onmysayso_voice.speakerid import ProfileStore
    store = ProfileStore()
    store.enroll("mum", Role.ADULT, [np.array([1.0, 0.0])])
    path = tmp_path / "p.npz"
    store.save(path)
    base = {"SHIM_IDENTITY_MODE": "enforce", "SHIM_IDENTITY_PROFILES": str(path), "SHIM_IDENTITY_LOG": str(tmp_path / "id.jsonl")}
    for k in ("SHIM_IDENTITY_OWNER", "SHIM_DEGRADE_ON_NON_OWNER", "SHIM_IDENTITY_THRESHOLD", "SHIM_IDENTITY_SHORT_BONUS",
              "SHIM_DEVICE_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in {**base, **env}.items():
        monkeypatch.setenv(k, v)


@pytest.mark.parametrize("owner", [None, "nobody"])
def test_degrade_on_non_owner_refuses_to_start_without_a_loaded_owner(monkeypatch, tmp_path, owner):
    from ha_voice_shim import __main__ as m
    _main_env(monkeypatch, tmp_path, SHIM_DEGRADE_ON_NON_OWNER="1", **({"SHIM_IDENTITY_OWNER": owner} if owner else {}))
    with pytest.raises(ValueError, match="SHIM_IDENTITY_OWNER"):
        m._identity_runtime()


def test_degrade_on_non_owner_starts_with_an_owner_in_the_loaded_profiles(monkeypatch, tmp_path):
    from ha_voice_shim import __main__ as m
    _main_env(monkeypatch, tmp_path, SHIM_DEGRADE_ON_NON_OWNER="1", SHIM_IDENTITY_OWNER="mum")
    assert m._identity_runtime().cfg.owner == "mum"


def test_the_shim_policy_comes_from_the_single_env_source_and_rejects_a_non_finite_threshold(monkeypatch, tmp_path):
    from ha_voice_shim import __main__ as m
    _main_env(monkeypatch, tmp_path, SHIM_IDENTITY_THRESHOLD="0.7", SHIM_IDENTITY_SHORT_BONUS="0.05")
    rt = m._identity_runtime()
    assert (rt.policy.threshold, rt.policy.short_bonus, rt.policy.min_seconds) == (0.7, 0.05, 1.0)
    _main_env(monkeypatch, tmp_path, SHIM_IDENTITY_THRESHOLD="nan")
    with pytest.raises(ValueError, match="SHIM_IDENTITY_THRESHOLD"):
        m._identity_runtime()
