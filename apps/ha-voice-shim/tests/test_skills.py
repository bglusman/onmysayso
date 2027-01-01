"""The skill path's device writes keep the allowlist and target rules; timers; the LLM path's shim-run tools."""

import copy
import json
import threading

import pytest

from ha_voice_shim.server import chat


def llm_script(*replies):
    """An upstream that returns the scripted OpenAI-style replies in order and records each request."""
    seen, it = [], iter(replies)

    def up(body):
        seen.append(copy.deepcopy(body))  # the shim mutates its request between calls: keep each call's own view
        return next(it)
    up.seen = seen
    return up


def say(text):
    return {"choices": [{"message": {"content": text}}]}


def call(name, args, cid="c1"):
    return {"choices": [{"message": {"content": "", "tool_calls": [
        {"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def device(kit, make_fast, utter, params, ha=None):
    fp = make_fast(kit.FakeRouter("ha_device", scores={"ha_device": 0.97, "timer": 0.01}, params=params),
                   ha_=ha)
    up = llm_script(say("LLM answered"))
    out = chat(kit.user(utter), up, "Q", fp)
    return out["message"]["content"], up, fp


# ------------------------------------------------------------------ device writes

def test_lights_in_a_named_room_are_switched_through_the_ha_rest_api(kit, make_fast, ha):
    reply, up, fp = device(kit, make_fast, "turn on the kitchen lights", {"action": "on", "device": "light", "room": "kitchen"})
    assert reply == "Okay, the kitchen lights are on." and up.seen == []
    assert ha.sent == [("POST", "/api/services/light/turn_on", {"entity_id": "light.kitchen_ceiling"}),
                       ("POST", "/api/services/light/turn_on", {"entity_id": "light.kitchen_counter"})]
    assert kit.rows(fp)[0]["skill"] == "ha_device"


def test_off_uses_turn_off(kit, make_fast, ha):
    device(kit, make_fast, "turn off the office light", {"action": "off", "device": "light", "room": "office"})
    assert ha.sent == [("POST", "/api/services/light/turn_off", {"entity_id": "light.office_lamp"})]


@pytest.mark.parametrize("utter,params", [
    ("turn off the lights", {"action": "off", "device": "light"}),                              # no target at all
    ("turn off the office and kitchen lights", {"action": "off", "device": "light"}),          # two rooms: never half-done
    ("turn on the thermostat", {"action": "on", "device": "thermostat", "room": "kitchen"}),   # not a light
    ("unlock the front door", {"action": "unlock", "device": "lock"}),
    ("open the garage door", {"action": "open", "device": "garage door"}),
    ("dim the kitchen lights", {"action": "dim", "device": "light", "room": "kitchen"}),       # not on or off
])
def test_anything_off_the_write_allowlist_never_reaches_ha_and_goes_to_the_llm(kit, make_fast, ha, utter, params):
    reply, up, fp = device(kit, make_fast, utter, params)
    assert ha.sent == [] and reply == "LLM answered" and len(up.seen) == 1
    row = kit.rows(fp)[0]
    assert row["decision"] == "llm" and row["skill_declined"].startswith("ha_device:")


def test_a_room_with_no_lights_declines(kit, make_fast, ha):
    reply, up, fp = device(kit, make_fast, "turn on the porch lights", {"action": "on", "device": "light", "room": "porch"})
    assert ha.sent == [] and reply == "LLM answered" and "no lights found" in kit.rows(fp)[0]["skill_declined"]


def test_non_light_entities_in_an_area_are_never_switched(kit, make_fast):
    ha = kit.FakeHA(areas={"kitchen": ["light.kitchen_ceiling", "switch.kitchen_coffee", "lock.kitchen_door"]})
    # area_lights filters to light.* even if HA (or a template mistake) returned other domains
    device(kit, make_fast, "turn on the kitchen lights", {"action": "on", "device": "light", "room": "kitchen"}, ha=ha)
    assert [b["entity_id"] for _, _, b in ha.sent] == ["light.kitchen_ceiling"]


def test_the_vet_call_rules_are_the_ones_the_skill_uses():
    from ha_voice_shim.allowlist import vet_call
    assert vet_call("intent__HassTurnOn", {"area": "kitchen", "domain": ["light"]}) is not None
    assert vet_call("intent__HassTurnOn", {"domain": ["light"]}) is None            # target required
    assert vet_call("intent__HassTurnOn", {"area": "kitchen", "domain": ["lock"]}) is None


def test_dry_run_sends_nothing_and_says_so(kit, make_fast):
    ha = kit.FakeHA(areas={"office": ["light.office_lamp"]}, dry_run=True)
    reply, _, _ = device(kit, make_fast, "turn on the office light", {"action": "on", "device": "light", "room": "office"}, ha=ha)
    assert ha.sent == [] and "dry run" in reply


def test_ha_down_during_a_device_command_is_spoken_not_hidden(kit, make_fast):
    reply, up, fp = device(kit, make_fast, "turn on the office light", {"action": "on", "device": "light", "room": "office"},
                           ha=kit.FakeHA(down=True))
    assert "couldn't reach Home Assistant" in reply and up.seen == []
    assert kit.rows(fp)[0]["result"] == "error"


# ------------------------------------------------------------------ timers

def test_timer_query_and_cancel(kit, make_fast):
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 600}))
    chat(kit.user("set a timer for ten minutes"), llm_script(), "Q", fp)
    fp.router.params = {}
    assert "left on the 10 minutes timer" in chat(kit.user("how long is left on the timer"), llm_script(), "Q", fp)["message"]["content"]
    assert chat(kit.user("cancel the timer"), llm_script(), "Q", fp)["message"]["content"] == "Cancelled 1 timer."


# ------------------------------------------------------------------ read-only tools the shim runs for the LLM

def test_shim_runs_get_time_and_gives_the_result_back_to_the_llm(kit, make_fast):
    fp = make_fast(kit.FakeRouter(None), memory=kit.FakeMemory())
    up = llm_script(call("get_time", {}), say("It is lunchtime."))
    out = chat(kit.user("is it lunchtime"), up, "Q", fp)
    assert out["message"]["content"] == "It is lunchtime." and "tool_calls" not in out["message"]
    second = up.seen[1]["messages"]
    assert second[-1]["role"] == "tool" and second[-1]["content"].startswith("It is ")
    assert {t["function"]["name"] for t in up.seen[0]["tools"]} >= {"get_time", "weather", "memory_search", "remember"}


def test_remember_then_search_round_trip_uses_the_memory_store(kit, make_fast):
    mem = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    chat(kit.user("remember that the spare key is in the blue bowl"),
         llm_script(call("remember", {"fact": "The spare key is in the blue bowl"}), say("Okay.")), "Q", fp)
    assert [e.text for e in mem.events] == ["The spare key is in the blue bowl"]
    assert mem.events[0].visibility == "household"
    up = llm_script(call("memory_search", {"query": "spare key"}), say("In the blue bowl."))
    out = chat(kit.user("where is the spare key"), up, "Q", fp)
    assert out["message"]["content"] == "In the blue bowl." and "blue bowl" in up.seen[1]["messages"][-1]["content"]


def test_off_the_record_remember_stores_nothing(kit, make_fast):
    mem = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    chat(kit.user("off the record remember my pin"),
         llm_script(call("remember", {"fact": "pin"}), say("Okay.")), "Q", fp)
    assert mem.events == []


def test_ha_tool_calls_pass_through_and_a_mixed_reply_drops_the_shim_call(kit, make_fast):
    fp = make_fast(kit.FakeRouter(None))
    both = {"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "a", "function": {"name": "get_time", "arguments": "{}"}},
        {"id": "b", "function": {"name": "intent__HassTurnOn", "arguments": json.dumps({"area": "office"})}}]}}]}
    out = chat(kit.user("it's dark in the office"), llm_script(both), "Q", fp)
    assert [c["function"]["name"] for c in out["message"]["tool_calls"]] == ["intent__HassTurnOn"]


def test_off_list_ha_tools_are_still_dropped_with_the_fast_path_on(kit, make_fast):
    fp = make_fast(kit.FakeRouter(None))
    out = chat(kit.user("open the garage"), llm_script(call("cover__HassOpenCover", {})), "Q", fp)
    assert "tool_calls" not in out["message"]


def test_a_model_that_loops_on_shim_tools_still_ends_with_an_answer(kit, make_fast):
    fp = make_fast(kit.FakeRouter(None))
    up = llm_script(*[call("get_time", {}, f"c{i}") for i in range(3)], say("Done looping."))
    out = chat(kit.user("what is the time, again and again"), up, "Q", fp)
    assert out["message"]["content"] == "Done looping." and "tools" not in up.seen[-1]


def test_memory_and_log_use_the_default_user(kit, make_fast):
    mem = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=mem)
    chat(kit.user("remember that the wifi is blue"), llm_script(call("remember", {"fact": "wifi is blue"}), say("Ok.")), "Q", fp)
    assert mem.events[0].said_by == "robin" and kit.rows(fp)[0]["user"] == "robin"


# ------------------------------------------------------------------ review fixes

@pytest.mark.parametrize("utter", ["which lights are on in the kitchen", "what lights are on in the office",
                                   "are the kitchen lights on", "is the office light on"])
def test_a_state_question_is_never_run_as_a_write(kit, make_fast, ha, utter):
    reply, up, fp = device(kit, make_fast, utter, {"action": "on", "device": "light", "room": "kitchen"})
    assert ha.sent == [] and reply == "LLM answered"
    assert "question" in kit.rows(fp)[0]["skill_declined"]


@pytest.mark.parametrize("utter,skill", [("what time is it", "time"), ("what's the date", "time"), ("what day is it", "time")])
def test_plain_clock_questions_take_the_clock_skill(kit, make_fast, utter, skill):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={}))
    chat(kit.user(utter), llm_script(), "Q", fp)
    assert kit.rows(fp)[0]["skill"] == skill


@pytest.mark.parametrize("utter", ["what time does the game start", "what is the date of the next eclipse",
                                   "what time is sunset tomorrow"])
def test_clock_questions_about_something_else_go_to_the_llm(kit, make_fast, utter):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={}))
    out = chat(kit.user(utter), llm_script(say("LLM answered")), "Q", fp)
    assert out["message"]["content"] == "LLM answered" and kit.rows(fp)[0]["decision"] == "llm"


@pytest.mark.parametrize("utter", ["what's the weather tomorrow", "will it rain tonight", "weather this weekend",
                                   "what's the weather forecast"])
def test_weather_for_another_day_goes_to_the_llm(kit, make_fast, utter):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={"type": "weather"}))
    out = chat(kit.user(utter), llm_script(say("LLM answered")), "Q", fp)
    assert out["message"]["content"] == "LLM answered" and "other than now" in kit.rows(fp)[0]["skill_declined"]


def test_cancelling_a_named_timer_cancels_only_that_one(kit, make_fast):
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 600}))
    chat(kit.user("set a timer for ten minutes"), llm_script(), "Q", fp)
    fp.skills.timers.set(300, "pasta")
    fp.router.params = {}
    assert chat(kit.user("cancel the pasta timer"), llm_script(), "Q", fp)["message"]["content"] == "Cancelled 1 timer."
    assert [label for label, _ in fp.skills.timers.remaining()] == ["10 minutes"]
    assert chat(kit.user("cancel the foo timer"), llm_script(), "Q", fp)["message"]["content"] == "No matching timers were running."


def test_the_write_allowlist_veto_declines_before_any_ha_call(kit, make_fast, ha, monkeypatch):
    from ha_voice_shim import skills
    monkeypatch.setattr(skills, "vet_call", lambda name, args: None)
    reply, _, fp = device(kit, make_fast, "turn on the kitchen lights", {"action": "on", "device": "light", "room": "kitchen"})
    assert ha.sent == [] and reply == "LLM answered" and "allowlist" in kit.rows(fp)[0]["skill_declined"]


def test_a_failure_part_way_through_a_room_says_how_many_were_switched(kit, make_fast):
    class Flaky(kit.FakeHA):
        def _req(self, method, path, body=None):
            if method == "POST" and path.startswith("/api/services") and self.sent:
                from onmysayso_tools.ha import HaError
                raise HaError("gone")
            return super()._req(method, path, body)
    ha = Flaky(areas={"kitchen": ["light.kitchen_ceiling", "light.kitchen_island"]})
    reply, _, fp = device(kit, make_fast, "turn on the kitchen lights", {"action": "on", "device": "light", "room": "kitchen"}, ha=ha)
    assert reply.startswith("I switched 1 of the 2 kitchen lights") and kit.rows(fp)[0]["result"] == "error"


def test_memory_tools_are_not_described_when_the_memory_store_is_missing(kit, make_fast):
    fp = make_fast(kit.FakeRouter(None), memory=None)
    up = llm_script(say("ok"))
    chat(kit.user("hello"), up, "Q", fp)
    system = up.seen[0]["messages"][0]["content"]
    assert "tell the time" in system and "remember" not in system.split("Say-So, the household")[1].split("\n\n")[0].lower().split("tell the time")[1]


def test_off_the_record_rows_carry_no_text_reply_or_conversation_id(kit, make_fast):
    fp = make_fast(kit.FakeRouter("ha_device", params={"action": "on", "device": "thermostat"}))
    chat(kit.user("off the record turn on the thermostat"), llm_script(say("x")), "Q", fp)
    row = kit.rows(fp)[0]
    assert (row["text"], row["reply"], row["conversation_id"], row["skill_declined"]) == (None, None, None, None)


def test_a_failed_router_build_is_retried_on_a_later_utterance(kit, make_fast, monkeypatch):
    from ha_voice_shim import fastpath
    fp = make_fast(router=None)
    tries = []

    def factory():
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("boom")
        return kit.FakeRouter(None)
    fp.start_router(factory)
    fp._thread.join(5)
    assert fp.router is None and "boom" in fp.router_error
    chat(kit.user("hi"), llm_script(say("a")), "Q", fp)          # too soon: still the LLM, no retry
    assert len(tries) == 1
    monkeypatch.setattr(fastpath, "RETRY_S", -1.0)
    chat(kit.user("hi"), llm_script(say("b")), "Q", fp)          # retry starts
    fp._thread.join(5)
    assert len(tries) == 2 and fp.router is not None


@pytest.mark.parametrize("utter", ["turn off the guest bedroom lights", "turn off the kitchen lights in ten minutes",
                                   "turn on the office lights later", "turn off the main bedroom light"])
def test_qualified_rooms_and_deferred_commands_are_not_run_now(kit, make_fast, ha, utter):
    room = "bedroom" if "bedroom" in utter else "kitchen" if "kitchen" in utter else "office"
    reply, up, fp = device(kit, make_fast, utter, {"action": "off", "device": "light", "room": room})
    assert ha.sent == [] and reply == "LLM answered"


def test_a_room_only_the_router_named_is_not_a_target(kit, make_fast, ha):
    reply, _, fp = device(kit, make_fast, "turn off the lights", {"action": "off", "device": "light", "room": "kitchen"})
    assert ha.sent == [] and kit.rows(fp)[0]["decision"] == "llm" and kit.rows(fp)[0]["skill_declined"].startswith("ha_device:")


def test_the_final_shim_tool_step_is_offered_no_tools_and_dispatches_nothing(kit, make_fast):
    fp = make_fast(kit.FakeRouter(None), memory=kit.FakeMemory())
    up = llm_script(*[call("get_time", {}, f"c{i}") for i in range(4)])  # the model keeps asking, even with no tools
    out = chat(kit.user("what is the time, again and again"), up, "Q", fp)
    tool_msgs = [m for m in up.seen[-1]["messages"] if m["role"] == "tool"]
    assert "tools" not in up.seen[-1] and len(up.seen) == 4 and len(tool_msgs) == 3
    assert "tool_calls" not in out["message"]


@pytest.mark.parametrize("utter", [
    "turn off all the lights except the kitchen", "don't turn off the kitchen lights", "turn off every light in the kitchen",
    "can you tell me if the kitchen lights are on", "tell me whether the office light is on",
    "turn off the kitchen lights in 10 min", "turn off the kitchen lights in half an hour",
    "turn off the kitchen lights at five", "turn off the kitchen lights in a few minutes",
])
def test_negated_all_questions_and_deferred_forms_never_run_as_a_write(kit, make_fast, ha, utter):
    reply, _, _ = device(kit, make_fast, utter, {"action": "off", "device": "light", "room": "kitchen"})
    assert ha.sent == [] and reply == "LLM answered"


@pytest.mark.parametrize("utter", ["what's the weather in Paris", "will the weather be nice", "weather for Boston"])
def test_weather_for_another_place_or_a_prediction_goes_to_the_llm(kit, make_fast, utter):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={"type": "weather"}))
    out = chat(kit.user(utter), llm_script(say("LLM answered")), "Q", fp)
    assert out["message"]["content"] == "LLM answered"


def test_plain_weather_and_light_commands_still_take_the_skill(kit, make_fast, ha):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={"type": "weather"}))
    assert "71 degrees" in chat(kit.user("what's the weather outside"), llm_script(), "Q", fp)["message"]["content"]
    reply, _, _ = device(kit, make_fast, "please turn off the kitchen lights", {"action": "off", "device": "light", "room": "kitchen"})
    assert reply == "Okay, the kitchen lights are off." and len(ha.sent) == 2


@pytest.mark.parametrize("utter", ["what's the weather inside", "what is the temperature in the house", "weather indoors",
                                   "what's the weather upstairs", "how warm is it in here"])
def test_indoor_weather_questions_are_declined_by_the_indoors_guard(kit, make_fast, utter):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={"type": "weather"}))
    out = chat(kit.user(utter), llm_script(say("LLM answered")), "Q", fp)
    assert out["message"]["content"] == "LLM answered"
    assert "not outside" in kit.rows(fp)[0]["skill_declined"]


@pytest.mark.parametrize("utter", ["what", "what is it", "what's", "what is the", "what is the thing"])
def test_a_fragment_or_a_bare_what_is_not_the_clock(kit, make_fast, utter):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={}))
    out = chat(kit.user(utter), llm_script(say("LLM answered")), "Q", fp)
    assert out["message"]["content"] == "LLM answered" and kit.rows(fp)[0]["skill"] is None


@pytest.mark.parametrize("utter", ["what is the time", "what's the current time", "what time is it now", "what is the date today",
                                   "what day is it", "tell me the time"])
def test_real_clock_questions_still_take_the_clock_skill(kit, make_fast, utter):
    fp = make_fast(kit.FakeRouter("fact_lookup", params={}))
    chat(kit.user(utter), llm_script(), "Q", fp)
    assert kit.rows(fp)[0]["skill"] == "time"


def test_a_voice_room_session_never_switches_devices(kit, make_fast, ha):
    from ha_voice_shim.server import openai_chat
    fp = make_fast(kit.FakeRouter("ha_device", scores={"ha_device": 0.97, "timer": 0.01},
                                  params={"action": "on", "device": "light", "room": "kitchen"}), ha_=ha)
    up = llm_script(say("I cannot do that from this room."))
    out = openai_chat({"messages": [{"role": "user", "content": "turn on the kitchen lights"}]}, up, "Q", fp)
    assert ha.sent == [] and out["choices"][0]["message"]["content"] == "I cannot do that from this room."
    assert kit.rows(fp)[0]["decision"] == "llm"  # declined: fell through to the LLM (a room row keeps no detail)


# ------------------------------------------------------------------ a voice room is a fixed, read-only policy

def _room(kit, make_fast, memory, router, *replies):
    from ha_voice_shim.server import openai_chat
    fp = make_fast(router, memory=memory)
    up = llm_script(*replies)
    out = openai_chat({"messages": [{"role": "user", "content": "remember that the safe code is 1234"}]}, up, "Q", fp)
    return out, up, fp


def _offered(request):
    return [t["function"]["name"] for t in request.get("tools") or []]


def test_given_a_room_when_the_llm_is_asked_then_it_is_offered_no_memory_tools(kit, make_fast):
    memory = kit.FakeMemory()
    _, up, _ = _room(kit, make_fast, memory, kit.FakeRouter(None), say("ok"))
    assert set(_offered(up.seen[0])) <= {"get_time", "weather"}


@pytest.mark.parametrize("name,args", [("remember", {"text": "the safe code is 1234"}),
                                       ("memory_search", {"query": "safe"}),
                                       ("remember", {}), ("not_a_tool", {})])
def test_given_a_room_when_the_llm_invents_a_shim_call_then_nothing_runs_and_the_store_is_untouched(
        kit, make_fast, name, args):
    memory = kit.FakeMemory()
    out, up, _ = _room(kit, make_fast, memory, kit.FakeRouter(None), call(name, args), say("done"))
    assert memory.events == []
    assert len(up.seen) == 1  # the invented call was not executed and fed back
    assert out["choices"][0]["message"]["content"]  # a spoken fallback, not an empty reply


@pytest.mark.parametrize("name,args", [("remember", {"text": "x"}), ("memory_search", {"query": "safe"})])
def test_given_a_room_when_the_llm_replies_with_a_shim_call_then_the_reply_carries_no_tool_calls(
        kit, make_fast, name, args):
    from ha_voice_shim.server import run_llm
    memory = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=memory)
    msg = run_llm({"messages": [{"role": "user", "content": "hi"}]}, llm_script(call(name, args)), "Q", fp, None, room=True)
    assert not msg.get("tool_calls") and memory.events == []


def test_given_a_room_when_the_llm_asks_for_the_clock_then_the_read_only_tool_still_runs(kit, make_fast):
    memory = kit.FakeMemory()
    out, up, _ = _room(kit, make_fast, memory, kit.FakeRouter(None), call("get_time", {}), say("It is late."))
    assert len(up.seen) == 2 and out["choices"][0]["message"]["content"] == "It is late."


def test_given_the_ha_session_when_the_llm_is_asked_then_memory_tools_are_still_offered(kit, make_fast):
    memory = kit.FakeMemory()
    fp = make_fast(kit.FakeRouter(None), memory=memory)
    up = llm_script(say("ok"))
    chat(kit.user("hello"), up, "Q", fp)
    assert {"memory_search", "remember"} <= set(_offered(up.seen[0]))


@pytest.mark.parametrize("skill", ["timer", "ha_device", "memory", "anything_new"])
def test_given_a_room_when_the_router_names_a_non_room_skill_then_it_is_declined_not_run(kit, make_fast, skill):
    from ha_voice_shim.server import openai_chat
    fp = make_fast(kit.FakeRouter(skill, scores={skill: 0.97}, params={"duration_s": 300}))
    up = llm_script(say("I can't from here."))
    out = openai_chat({"messages": [{"role": "user", "content": "set a timer for 5 minutes"}]}, up, "Q", fp)
    assert out["choices"][0]["message"]["content"] == "I can't from here."
    assert fp.skills.timers.remaining() == []
    assert kit.rows(fp)[0]["decision"] == "llm"


def test_given_the_room_allowlist_then_only_the_read_only_skill_is_in_it():
    from ha_voice_shim import fastpath, skills
    assert skills.ROOM_SKILLS == frozenset({"fact_lookup"})
    assert fastpath.ROOM_SKILLS is skills.ROOM_SKILLS  # one list: widening it cannot go unnoticed


def test_given_a_room_when_asked_the_time_then_the_clock_skill_runs(kit, make_fast):
    from ha_voice_shim.server import openai_chat
    fp = make_fast(kit.FakeRouter("fact_lookup", params={}))
    up = llm_script()
    out = openai_chat({"messages": [{"role": "user", "content": "what time is it"}]}, up, "Q", fp)
    assert up.seen == [] and kit.rows(fp)[0]["skill"] == "time" and out["choices"][0]["message"]["content"]


# ------------------------------------------------------------------ room privacy matrix: a room turn is always private

ROOM_TEXTS = ["what is the weather like", "keep this private, what is the weather", "off the record, hello there",
              "guest mode", "tell me a joke"]


@pytest.mark.parametrize("router_mode", ["local", "hedged", "hosted"])
@pytest.mark.parametrize("text", ROOM_TEXTS)
def test_given_a_room_turn_when_routed_then_the_router_is_told_private_and_the_row_keeps_no_words(
        kit, make_fast, router_mode, text):
    from ha_voice_shim.server import openai_chat
    router = kit.FakeRouter(None)
    fp = make_fast(router)
    fp.mode = router_mode
    up = llm_script(say("Sunny."))
    out = openai_chat({"messages": [{"role": "user", "content": text}]}, up, "Q", fp)
    assert out["choices"][0]["message"]["content"] == "Sunny."
    assert router.calls == [(text, True)]  # never private=False: no hosted router for a room
    (row,) = kit.rows(fp)
    assert row["text"] is None and row["reply"] is None and row["conversation_id"] is None
    assert row["user"] != "robin" and row["privacy_mode"] != "normal"


def test_given_the_ha_session_when_a_normal_turn_is_routed_then_it_is_not_private_and_is_logged_as_before(
        kit, make_fast):
    router = kit.FakeRouter(None)
    fp = make_fast(router)
    chat(kit.user("what is the weather like"), llm_script(say("Sunny.")), "Q", fp)
    assert router.calls == [("what is the weather like", False)]
    (row,) = kit.rows(fp)
    assert row["text"] == "what is the weather like" and row["user"] == "robin" and row["privacy_mode"] == "normal"


def test_shim_tools_run_supplies_memory_policy_when_memory_is_none(kit, monkeypatch):
    from ha_voice_shim import skills as shim_skills
    from onmysayso_memory.memory import MemoryPolicy
    from onmysayso_tools.logic import TimerManager

    seen = []
    real_dispatch = shim_skills.dispatch

    def spy(name, args, ctx):
        seen.append(ctx.memory)
        return real_dispatch(name, args, ctx)

    monkeypatch.setattr(shim_skills, "dispatch", spy)
    tools = shim_skills.ShimTools(kit.FakeHA(), TimerManager(lambda _: None), None)
    tools.run("get_time", {})
    assert len(seen) == 1 and isinstance(seen[0], MemoryPolicy)


def test_tool_calls_without_a_memory_store_do_not_start_a_thread_each(kit):
    from ha_voice_shim import skills as shim_skills
    from onmysayso_tools.logic import TimerManager

    tools = shim_skills.ShimTools(kit.FakeHA(), TimerManager(lambda _: None), None)
    before = threading.active_count()
    for _ in range(5):
        tools.run("get_time", {})
    assert threading.active_count() == before


def test_a_named_timer_late_in_a_long_request_does_not_cancel_the_others(kit):
    from ha_voice_shim.skills import Skills
    from onmysayso_tools.logic import TimerManager

    skills = Skills(kit.FakeHA(), TimerManager(lambda _: None))
    skills.timers.set(300, "pasta")
    skills.timers.set(300, "egg")
    assert skills.run("timer", {"action": "cancel"}, "um " * 170 + "cancel the pasta timer").ok
    assert [label for label, _ in skills.timers.remaining()] == ["egg"]
