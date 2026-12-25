"""The tool agent with a fake LLM: dispatch loop, step cap, privacy gating, allowlist, memory follow-ups."""

import json

import numpy as np
import pytest

from onmysayso_tools import tools
from onmysayso_tools.ha import OFFICE_LIGHTS, HaClient
from onmysayso_memory.memory import (
    LogMemory,
    MemoryPolicy,
    Privacy,
    Viewer,
    privacy_from_config,
)
from ptt_demo.pipeline import Assistant, Components
from onmysayso_router.hedged import HedgedRouter
from onmysayso_router.route import RouteResult, extract_params

AUDIO = np.zeros(16000, np.float32)


class Rules:
    name = "rules"

    def route(self, text):
        t = text.lower()
        skill = "timer" if "timer" in t else None
        return RouteResult(skill, {skill or "none": 0.9}, extract_params(skill, text), False, 1)


class FakeLLM:
    """Scripted: each step pops the next list of events; records the messages and tools it was given."""

    def __init__(self, name, script=None, always_tool=None, fail=False):
        self.name, self.script, self.always_tool, self.fail = name, list(script or []), always_tool, fail
        self.calls = []

    def chat(self, messages, tools_):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in tools_]})
        if self.fail:
            raise RuntimeError("down")
        if self.always_tool and tools_:
            yield "tool_calls", [{"id": "c", "name": self.always_tool, "args": {}}]
            return
        step = self.script.pop(0) if self.script else [("text", "Done.")]
        yield from step


class Sink:
    def start(self, sr):
        pass

    def write(self, a):
        pass

    def finish(self, tag):
        pass


def make(texts, hosted=None, local=None, memory=None, ha=None, **kw):
    it = iter(texts)

    def stt(x):
        s = next(it)
        return s, {"filter": "ok", "raw": s}
    c = Components(stt=stt, router=HedgedRouter("local", None, Rules()), llm=None, local_llm=None,
                   tts=(24000, lambda s: iter([np.zeros(10, np.float32)])), sink=Sink(),
                   ha=ha or HaClient(token=None), timer_scale=0.001, agent_hosted=hosted, agent_local=local,
                   memory=memory, **{"user": "robin", "max_steps": 4, **kw})
    return Assistant(c)


def call(name, **args):
    return [("tool_calls", [{"id": f"id_{name}", "name": name, "args": args}])]


def test_tool_loop_dispatches_and_speaks_summary():
    llm = FakeLLM("hosted", [call("get_time"), [("text", "It's about noon.")]])
    a = make(["what time is it"], hosted=llm, local=FakeLLM("local"))
    t = a.turn(AUDIO)
    assert t.route["tools"] == ["get_time"] and t.reply == "It's about noon."
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["content"].startswith("It is ")


def test_step_cap_forces_an_answer_without_tools():
    llm = FakeLLM("hosted", always_tool="get_time")
    a = make(["loop forever"], hosted=llm, local=FakeLLM("local"))
    t = a.turn(AUDIO)
    assert len(llm.calls) == 4 and llm.calls[-1]["tools"] == []
    assert t.route["steps"] == 4 and t.reply == "Done."


def test_private_turn_is_local_with_no_network_tools(monkeypatch):
    hosted, local = FakeLLM("hosted"), FakeLLM("local", [call("web_search", query="gift ideas"), [("text", "Ok.")]])
    monkeypatch.setattr(tools, "_web_search", lambda c, a: (_ for _ in ()).throw(AssertionError("network!")))
    a = make(["this is private, what should I get my wife"], hosted=hosted, local=local)
    t = a.turn(AUDIO)
    assert hosted.calls == [] and t.private
    assert "web_search" not in local.calls[0]["tools"] and "fetch_url" not in local.calls[0]["tools"]
    assert "not allowed on a private turn" in local.calls[1]["messages"][-1]["content"]


def test_private_turn_uses_local_tts_when_voice_is_hosted():
    used = []
    a = make(["private: hi"], hosted=FakeLLM("hosted"), local=FakeLLM("local"))
    a.c.tts = (24000, lambda s: used.append("hosted") or iter([np.zeros(1)]))
    a.c.tts_local = (24000, lambda s: used.append("local") or iter([np.zeros(1)]))
    a.c.tts_hosted = True
    a.turn(AUDIO)
    assert used and set(used) == {"local"}


def test_allowlist_holds_through_the_tool_path():
    ha = HaClient(token=None, allowlist=frozenset())  # nothing allowed
    llm = FakeLLM("hosted", [call("office_light", on=True), [("text", "I couldn't.")]])
    a = make(["turn on the lights please"], hosted=llm, local=FakeLLM("local"), ha=ha)
    a.turn(AUDIO)
    assert ha.calls == []
    assert "refused" in llm.calls[1]["messages"][-1]["content"] or "error" in llm.calls[1]["messages"][-1]["content"]


def test_office_light_tool_is_dry_run_on_the_one_entity():
    ha = HaClient(token=None)
    llm = FakeLLM("hosted", [call("office_light", on=False), [("text", "Off.")]])
    make(["lights off in here"], hosted=llm, local=FakeLLM("local"), ha=ha).turn(AUDIO)
    assert ha.calls == [{"method": "POST", "path": "/api/services/light/turn_off",
                         "body": {"entity_id": next(iter(OFFICE_LIGHTS))}, "dry_run": True}]


def test_ha_state_is_read_only_get():
    class Ha(HaClient):
        def state(self, eid):
            return {"state": "21.5", "attributes": {"unit_of_measurement": "°C", "secret": "x"}}
    out = json.loads(tools.dispatch("ha_state", {"entity_id": "sensor.office_temp"},
                                    tools.ToolContext(make([], ha=Ha(token=None)), None, "b", "s")))
    assert out["state"] == "21.5" and "secret" not in out["attributes"]
    assert "error" in tools.dispatch("ha_state", {"entity_id": "../api/services"},
                                     tools.ToolContext(make([]), None, "b", "s"))


def test_hosted_failure_falls_back_to_local():
    a = make(["why is the sky blue"], hosted=FakeLLM("hosted", fail=True),
             local=FakeLLM("local", [[("text", "Rayleigh scattering.")]]))
    t = a.turn(AUDIO)
    assert t.reply == "Rayleigh scattering." and any("failed" in n for n in t.notes)


def test_filler_spoken_before_slow_tool(monkeypatch):
    monkeypatch.setattr(tools.BY_NAME["web_search"], "fn", lambda c, a: '{"results": []}')
    llm = FakeLLM("hosted", [call("web_search", query="lasagna recipe"), [("text", "Found one.")]])
    t = make(["find me a lasagna recipe"], hosted=llm, local=FakeLLM("local")).turn(AUDIO)
    assert t.reply.startswith("Let me look that up.") and t.reply.endswith("Found one.")


def test_timer_follow_up_goes_to_agent_with_history(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    llm = FakeLLM("hosted", [call("cancel_timer"), call("set_timer", seconds=600),
                             [("text", "Changed it to ten minutes.")]])
    a = make(["set a timer for 5 minutes", "make it ten minutes"], hosted=llm, local=FakeLLM("local"), memory=mem)
    assert a.turn(AUDIO).action == "timer"  # fast path
    t = a.turn(AUDIO)
    assert t.action == "llm" and t.route["tools"] == ["cancel_timer", "set_timer"]
    sys_prompt = llm.calls[0]["messages"][0]["content"]
    assert "User: set a timer for 5 minutes" in sys_prompt and "Timer set for 5 minutes" in sys_prompt
    assert [lab for lab, _ in a.timers.remaining()] == ["10 minutes"]
    a.timers.cancel_all()


def test_remember_then_recall_across_sessions(tmp_path):
    path = tmp_path / "m.sqlite"
    mem = MemoryPolicy(LogMemory(path))
    llm = FakeLLM("hosted", [call("remember", fact="Grandma's birthday is March 3"), [("text", "Got it.")]])
    make(["remember that grandma's birthday is March 3"], hosted=llm, local=FakeLLM("local"), memory=mem).turn(AUDIO)
    mem.flush()
    mem2 = MemoryPolicy(LogMemory(path))  # a new launch: new session, same log
    llm2 = FakeLLM("hosted", [[("text", "March third.")]])
    make(["when is grandma's birthday"], hosted=llm2, local=FakeLLM("local"), memory=mem2).turn(AUDIO)
    assert "Grandma's birthday is March 3" in llm2.calls[0]["messages"][0]["content"]  # hot profile


def test_private_turn_never_reaches_hosted_context(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    hosted = FakeLLM("hosted", [[("text", "Sure.")]])
    local = FakeLLM("local", [[("text", "Noted privately.")]])
    a = make(["private: my PIN hint is kayak", "what did I just say"], hosted=hosted, local=local, memory=mem)
    a.turn(AUDIO)
    a.turn(AUDIO)
    mem.flush()
    assert "kayak" not in json.dumps(hosted.calls)
    stored = mem.backend.search("kayak", __import__("onmysayso_memory.memory", fromlist=["Viewer"]).Viewer("robin", True))
    assert stored and all(e.visibility == "person" for e in stored)


def test_recipe_follow_up_sees_tool_result_in_window(tmp_path, monkeypatch):
    monkeypatch.setattr(tools.BY_NAME["fetch_url"], "fn", lambda c, a: "RECIPE: Lemon Chicken\nIngredients: lemon")
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    llm = FakeLLM("hosted", [call("fetch_url", url="https://x.test/r"), [("text", "Lemon chicken.")],
                             [("text", "It was lemon chicken.")]])
    a = make(["find me a chicken recipe", "what was that recipe"], hosted=llm, local=FakeLLM("local"), memory=mem)
    a.turn(AUDIO)
    a.turn(AUDIO)
    assert "RECIPE: Lemon Chicken" in llm.calls[-1]["messages"][0]["content"]


def test_unknown_tool_and_missing_args_do_not_crash():
    ctx = tools.ToolContext(make([]), None, "b", "s")
    assert "unknown tool" in tools.dispatch("rm_rf", {}, ctx)
    assert "missing" in tools.dispatch("set_timer", {}, ctx)


def test_page_text_extracts_recipe_json_ld():
    page = ('<html><script type="application/ld+json">{"@graph":[{"@type":"Recipe","name":"Soup",'
            '"recipeIngredient":["water","salt"],"recipeInstructions":[{"text":"Boil."}]}]}</script>'
            '<nav>menu</nav><p>Hello</p></html>')
    out = tools.page_text(page)
    assert out.startswith("RECIPE: Soup") and "water; salt" in out and "Boil." in out and "menu" not in out


def test_go_client_drops_tool_message_name_and_checks_billing():
    from onmysayso_tools.agent import GoToolChat

    class Client:
        def __init__(self):
            self.bodies, self.accounted = [], 0

        def _request(self, method, path, body):
            self.bodies.append(body)
            return {"choices": [{"message": {"content": "Hi.", "tool_calls": [
                {"id": "t1", "function": {"name": "get_time", "arguments": "{}"}}]}}]}

        def _account(self, d):
            self.accounted += 1

    c = Client()
    evs = list(GoToolChat("claude-haiku-5-5", client=c).chat(
        [{"role": "tool", "tool_call_id": "x", "name": "get_time", "content": "noon"}], []))
    assert "name" not in c.bodies[0]["messages"][0] and c.accounted == 1
    assert evs == [("text", "Hi."), ("tool_calls", [{"id": "t1", "name": "get_time", "args": {}}])]


# ------------------------------------------------------------------ guest mode and privacy modes


def rows(mem):
    mem.flush()
    return mem.backend.db.execute("SELECT said_by, text FROM events").fetchall()


def test_guest_never_writes_and_gets_marker_on_every_reply(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    mem.backend.append(__import__("onmysayso_memory.memory", fromlist=["Event"]).Event(
        session_id="old", said_by="robin", kind="remember", text="Robin's PIN hint is kayak"))
    hosted = FakeLLM("hosted")
    llm = FakeLLM("local", [[("text", "Hello there.")], [("text", "Sure.")], [("text", "Again.")]])
    a = make(["hi", "what did I say", "and again"], hosted=hosted, local=llm, memory=mem,
             user="guest", guest=True)
    t1, t2, t3 = a.turn(AUDIO, "g1"), a.turn(AUDIO, "g2"), a.turn(AUDIO, "g3")
    assert t1.reply == "Guest mode, I won't remember this. Hello there."
    assert t2.reply == "Guest mode: Sure." and t3.reply == "Guest mode: Again."
    assert all(t.guest for t in (t1, t2, t3)) and t1.line().startswith("[GUEST] ")
    assert rows(mem) == [("robin", "Robin's PIN hint is kayak")]  # nothing new persisted
    sys2 = llm.calls[1]["messages"][0]["content"]
    assert "kayak" not in sys2 and "User: hi" in sys2  # own session window only, no hot profile
    assert hosted.calls == []  # guests: local LLM only


def test_guest_marker_on_fast_path_and_no_speech_replies(tmp_path):
    a = make(["set a timer for 5 minutes", ""], hosted=FakeLLM("hosted"), local=FakeLLM("local"),
             memory=MemoryPolicy(LogMemory(tmp_path / "m.sqlite")), user="guest", guest=True)
    assert a.turn(AUDIO).reply.startswith("Guest mode, I won't remember this. ")
    assert a.turn(AUDIO).reply == "Guest mode: Sorry, I didn't catch that."


def test_guest_marker_text_is_configurable(tmp_path):
    a = make(["hi"], hosted=FakeLLM("hosted"), local=FakeLLM("local"), user="guest", guest=True,
             guest_markers=("Visitor, not saved.", "Visitor:"))
    assert a.turn(AUDIO).reply == "Visitor, not saved. Done."


def test_guest_remember_refuses(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    llm = FakeLLM("local", [call("remember", fact="my car is blue"), [("text", "I can't, sorry.")]])
    a = make(["remember my car is blue"], hosted=FakeLLM("hosted"), local=llm, memory=mem, user="guest", guest=True)
    t = a.turn(AUDIO)
    assert "can't remember" in t.tool_results[0][2] and rows(mem) == []
    assert mem.recent(Viewer("guest", guest=True)) and all(e.kind != "remember" for e in mem._window)


def test_guest_memory_search_sees_only_own_window(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    mem.backend.append(__import__("onmysayso_memory.memory", fromlist=["Event"]).Event(
        session_id="old", said_by="robin", kind="remember", text="the safe code is kayak"))
    llm = FakeLLM("local", [call("memory_search", query="kayak", scope="household"), [("text", "No.")]])
    t = make(["what's the safe code kayak"], hosted=FakeLLM("hosted"), local=llm, memory=mem, user="guest",
             guest=True).turn(AUDIO)
    assert "safe code is kayak" not in t.tool_results[0][2]


def test_custom_private_phrase_is_local_and_person_visible(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    hosted, local = FakeLLM("hosted"), FakeLLM("local", [[("text", "Noted.")]])
    priv = privacy_from_config({"users": {"robin": {"private_phrases": ["just between us"]}}}, "robin", None)
    t = make(["just between us, I lost my keys"], hosted=hosted, local=local, memory=mem, privacy=priv).turn(AUDIO)
    assert t.private and t.mode == "private" and hosted.calls == []
    assert "web_search" not in local.calls[0]["tools"]
    mem.flush()
    assert {r[0] for r in mem.backend.db.execute("SELECT visibility FROM events")} == {"person"}


def test_off_the_record_device_never_writes_a_turn(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    local = FakeLLM("local", [[("text", "Okay.")]])
    t = make(["what's for dinner"], hosted=FakeLLM("hosted"), local=local, memory=mem,
             privacy=Privacy(device_mode="off_the_record")).turn(AUDIO)
    assert t.mode == "off_the_record" and t.no_store and t.private
    assert rows(mem) == []


# ------------------------------------------------------------------ resolved privacy reaches every stage


class SpyRouter(Rules):
    name = "spy-hosted"

    def __init__(self):
        self.calls = []

    def route(self, text):
        self.calls.append(text)
        return super().route(text)


HOUSE_CFG = {"users": {"robin": {"private_phrases": ["just between us"]}},
             "devices": {"default": "office", "office": {}, "guest-room": {"default_mode": "off_the_record"}}}


@pytest.mark.parametrize("case,text,kw", [
    ("custom phrase", "just between us, set a timer for 5 minutes",
     {"privacy": privacy_from_config(HOUSE_CFG, "robin", "office")}),
    ("device default", "set a timer for 5 minutes", {"privacy": privacy_from_config(HOUSE_CFG, "robin", "guest-room")}),
    ("user default", "set a timer for 5 minutes", {"privacy": Privacy(user_mode="private")}),
    ("guest", "set a timer for 5 minutes", {"user": "guest", "guest": True}),
])
def test_hedged_router_never_sees_a_local_only_turn(case, text, kw):
    spy = SpyRouter()
    a = make([text], hosted=FakeLLM("hosted"), local=FakeLLM("local"), **kw)
    a.c.router = HedgedRouter("hedged", spy, Rules(), 1.0)
    t = a.turn(AUDIO)
    assert spy.calls == [], case
    assert t.route["used"] == "local" and t.route["reason"] == "private"


def test_hedged_router_still_used_on_a_normal_turn():
    spy = SpyRouter()
    a = make(["set a timer for 5 minutes"], hosted=FakeLLM("hosted"), local=FakeLLM("local"))
    a.c.router = HedgedRouter("hedged", spy, Rules(), 1.0)
    assert a.turn(AUDIO).route["used"] == "hosted" and spy.calls


def test_guest_is_local_llm_and_tts_but_keeps_web_tools():
    hosted, local = FakeLLM("hosted"), FakeLLM("local", [[("text", "Paris.")]])
    used = []
    a = make(["what is the capital of France"], hosted=hosted, local=local, user="guest", guest=True)
    a.c.tts = (24000, lambda s: used.append("hosted") or iter([np.zeros(1)]))
    a.c.tts_local = (24000, lambda s: used.append("local") or iter([np.zeros(1)]))
    a.c.tts_hosted = True
    t = a.turn(AUDIO)
    assert hosted.calls == [] and t.reply == "Guest mode, I won't remember this. Paris."
    assert {"web_search", "fetch_url"} <= set(local.calls[0]["tools"])
    assert set(used) == {"local"}


def test_guest_plain_chat_uses_the_local_llm():
    class LLM:
        def __init__(self, name):
            self.name, self.calls = name, []

        def stream(self, text):
            self.calls.append(text)
            yield "Hi."
    hosted, local = LLM("hosted"), LLM("local")
    a = make(["hello there"], user="guest", guest=True)
    a.c.llm, a.c.local_llm = hosted, local
    a.turn(AUDIO)
    assert hosted.calls == [] and local.calls


def test_tool_calls_on_the_final_step_are_never_dispatched():
    class Stubborn:
        name = "stubborn"

        def __init__(self):
            self.n = 0

        def chat(self, messages, tools_):
            self.n += 1
            yield "tool_calls", [{"id": f"c{self.n}", "name": "set_timer", "args": {"seconds": 60}}]
    a = make(["start a countdown for the pasta"], hosted=None, local=Stubborn(), max_steps=2)
    t = a.turn(AUDIO)
    assert t.route["tools"] == ["set_timer"] and len(a.timers.remaining()) == 1  # step 1 only
    assert any("final step asked for tools" in n for n in t.notes)


def test_remember_off_the_record_refuses_honestly(tmp_path):
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    llm = FakeLLM("local", [call("remember", fact="my bike lock code is 4242"), [("text", "Ok.")]])
    t = make(["off the record, remember my bike lock code is 4242"], hosted=FakeLLM("hosted"), local=llm,
             memory=mem).turn(AUDIO)
    assert t.tool_results[0][2] == "This turn is off the record, so nothing was stored."
    assert rows(mem) == [] and all(e.kind != "remember" for e in mem._window)


def test_hosted_forget_cannot_touch_or_reveal_private_memories(tmp_path):
    from onmysayso_memory.memory import Event
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    mem.backend.append(Event(session_id="old", said_by="robin", kind="remember", text="kayak lock is 1234",
                             visibility="person"))
    ctx = tools.ToolContext(None, mem, "robin", "s1", private=False)
    assert tools.dispatch("forget", {"what": "kayak"}, ctx) == "Nothing matched 'kayak'."
    assert mem.profile(Viewer("robin", local=True)) == "kayak lock is 1234"
    local = tools.ToolContext(None, mem, "robin", "s1", private=True)
    assert tools.dispatch("forget", {"what": "kayak"}, local).startswith("Forgot 1 item")


# ------------------------------------------------------------------ HA read allowlist


class StateHa(HaClient):
    def state(self, eid):
        self.reads = [*getattr(self, "reads", []), eid]
        return {"state": "x", "attributes": {}}


def ha_ctx(ha, **kw):
    class A:
        c = type("C", (), {"ha": ha})()
    return tools.ToolContext(A(), MemoryPolicy(__import__("onmysayso_memory.memory", fromlist=["NoMemory"]).NoMemory()),
                             "robin", "s1", **kw)


@pytest.mark.parametrize("eid,kw,ok", [
    ("weather.forecast_home", {"guest": True}, True),
    ("sensor.office_temperature", {"child": True}, True),
    ("lock.front_door", {}, False),
    ("sensor.bedroom_temperature", {}, False),
    ("person.robin", {}, False),
])
def test_ha_state_follows_the_read_allowlist(eid, kw, ok):
    ha = StateHa(token=None)
    out = tools.dispatch("ha_state", {"entity_id": eid}, ha_ctx(ha, **kw))
    assert out.startswith("refused") is (not ok) and (getattr(ha, "reads", []) == [eid]) is ok


def test_ha_denylist_beats_an_explicit_read_entry_for_guests_and_children():
    ha = StateHa(token=None, read_allowlist=frozenset({"lock.front_door"}))
    assert tools.dispatch("ha_state", {"entity_id": "lock.front_door"}, ha_ctx(ha)).startswith('{"entity_id"')
    for kw in ({"guest": True}, {"child": True}):
        assert tools.dispatch("ha_state", {"entity_id": "lock.front_door"}, ha_ctx(ha, **kw)).startswith("refused")


def test_office_light_found_by_name_with_more_than_one_allowed_entity():
    ha = HaClient(token=None, allowlist=OFFICE_LIGHTS | {"light.office_desk"})
    out = tools.dispatch("office_light", {"on": True}, ha_ctx(ha))
    assert "dry run" in out and ha.calls[0]["body"] == {"entity_id": "light.office_lamp"}
