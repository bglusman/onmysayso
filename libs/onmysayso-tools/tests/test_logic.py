import time

import pytest

from onmysayso_tools.ha import OFFICE_LIGHTS, AllowlistError, HaClient, check_allowed
from onmysayso_tools.logic import (
    TimerManager,
    describe_duration,
    is_private,
    plan_action,
    strip_wake,
)
from onmysayso_router.hedged import HedgedRouter
from onmysayso_router.route import RouteResult

OFFICE = next(iter(OFFICE_LIGHTS))


# ------------------------------------------------------------------ allowlist
def test_office_light_allowed():
    check_allowed(OFFICE, "turn_on")
    check_allowed(OFFICE, "turn_off")


@pytest.mark.parametrize("entity,service", [
    ("light.kitchen", "turn_on"),  # other room
    ("switch.office_wall_button", "turn_on"),  # office, wrong domain
    ("lock.front_door", "turn_off"),
    (OFFICE, "toggle"),  # allowed entity, service not allowed
    (OFFICE.replace("light.", "switch."), "turn_on"),
])
def test_allowlist_refuses(entity, service):
    with pytest.raises(AllowlistError):
        check_allowed(entity, service)


def test_client_refuses_before_any_request():
    ha = HaClient(token="x", dry_run=False, url="http://127.0.0.1:9")  # would fail if it tried the network
    with pytest.raises(AllowlistError):
        ha.light("light.bedroom", True)
    assert ha.calls == []


def test_client_dry_run_logs_exact_call():
    ha = HaClient(token=None)
    call = ha.light(OFFICE, True)
    assert call == {"method": "POST", "path": "/api/services/light/turn_on", "body": {"entity_id": OFFICE},
                    "dry_run": True}


def test_no_token_forces_dry_run(monkeypatch):
    monkeypatch.delenv("HOME_ASSISTANT_TOKEN", raising=False)
    monkeypatch.delenv("HASS_TOKEN", raising=False)
    assert HaClient.from_env(dry_run=False).dry_run


# ------------------------------------------------------------------ privacy, wake
@pytest.mark.parametrize("text,want", [("private: what should I get mum", True), ("Keep this PRIVATE", True),
                                        ("privately, tell me", True), ("the privateer ship", False),
                                        ("what's the weather", False)])
def test_privacy_rule(text, want):
    assert is_private(text) is want


def test_strip_wake():
    assert strip_wake("Librarian, set a timer for one minute.") == "set a timer for one minute."
    assert strip_wake("set a timer") == "set a timer"


# ------------------------------------------------------------------ skill mapping
def test_plan_timer_and_light_and_weather():
    assert plan_action("timer", False, {"duration_s": 60}, "set a timer").params == {"action": "set",
                                                                                    "duration_s": 60}
    a = plan_action("ha_device", False, {"device": "light", "room": "office", "action": "on"},
                    "turn on the office light")
    assert (a.kind, a.params) == ("light", {"on": True})
    assert plan_action("fact_lookup", False, {"type": "weather"}, "what's the weather").kind == "weather"
    assert plan_action(None, False, {}, "why is the sky blue").kind == "llm"
    assert plan_action("fact_lookup", False, {"type": "fact"}, "capital of France").kind == "llm"


def test_plan_refuses_other_rooms_and_clarifies():
    assert plan_action("ha_device", False, {"device": "light", "room": "kitchen", "action": "on"},
                       "turn on the kitchen light").kind == "say"
    assert plan_action("ha_device", False, {"device": "light", "room": "office"},
                       "the office light").kind == "clarify"
    assert plan_action("timer", True, {}, "set it").kind == "clarify"
    assert plan_action("timer", False, {}, "set a timer").kind == "clarify"


def test_describe_duration():
    assert describe_duration(60) == "1 minute"
    assert describe_duration(90) == "90 seconds"
    assert describe_duration(7200) == "2 hours"


# ------------------------------------------------------------------ timer
def test_timer_fires_and_cancels():
    done = []
    tm = TimerManager(done.append, scale=0.01)
    tm.set(5)
    assert tm.pending == 1
    assert tm.wait(2)
    assert done == ["5 seconds"]
    tm.set(600)
    assert tm.cancel_all() == 1 and tm.pending == 0


# ------------------------------------------------------------------ routing glue
class Fake:
    def __init__(self, name, skill="timer", delay=0.0, fail=False):
        self.name, self.skill, self.delay, self.fail, self.calls = name, skill, delay, fail, []

    def route(self, text):
        self.calls.append(text)
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        return RouteResult(self.skill, {self.skill: 0.9}, {}, False, self.delay * 1000)


def test_hedged_prefers_hosted():
    h, lo = Fake("h", "timer"), Fake("l", "recipe")
    r = HedgedRouter("hedged", h, lo, 1.0).route("set a timer")
    assert (r.used, r.result.skill) == ("hosted", "timer")
    assert lo.calls == ["set a timer"]  # local always runs in parallel


def test_hedged_timeout_and_error_fall_back_to_local():
    r_timeout = HedgedRouter("hedged", Fake("h", delay=0.5), Fake("l", "recipe"), 0.05)
    r_error = HedgedRouter("hosted", Fake("h", fail=True), Fake("l", "recipe"))
    try:
        assert r_timeout.route("x").used == "local"
        r = r_error.route("x")
        assert (r.used, r.result.skill) == ("local", "recipe") and "error" in r.reason
    finally:
        for router in (r_timeout, r_error):
            router.local_pool.shutdown(wait=True)
            router.hosted_pool.shutdown(wait=True)


def test_private_never_reaches_hosted():
    h = Fake("h")
    r = HedgedRouter("hedged", h, Fake("l")).route("remind me about the gift", private=True)
    assert r.used == "local" and r.reason == "private" and h.calls == []


def test_router_takes_the_resolved_decision_not_the_text():
    """The pipeline resolves privacy (device, user, custom phrases, guest); the router must not re-derive it."""
    h = Fake("h")
    assert HedgedRouter("hosted", h, Fake("l")).route("just between us", private=True).used == "local"
    assert h.calls == []


def test_hung_hosted_calls_never_starve_the_local_path():
    lo = Fake("l", "recipe")
    r = HedgedRouter("hedged", Fake("h", delay=0.4), lo, 0.03)
    try:
        for _ in range(6):  # more hung hosted calls than the hosted pool has threads
            res = r.route("x")
            assert res.used == "local" and res.ms < 200
    finally:
        r.local_pool.shutdown(wait=True)
        r.hosted_pool.shutdown(wait=True)


def test_local_mode_never_calls_hosted():
    h = Fake("h")
    HedgedRouter("local", h, Fake("l")).route("what time is it")
    assert h.calls == []


# ------------------------------------------------------------------ light naming (hands-free run bug)
@pytest.mark.parametrize("params,text", [
    ({"device": "office light", "action": "on"}, "turn on the office light"),
    ({"device": "office lights", "room": "office", "action": "on"}, "turn on the office lights"),
    ({"device": "the office lamp", "action": "on"}, "turn on the office lamp"),
    ({"device": "spots", "room": "the office", "action": "on"}, "switch on the spots in the office"),
    ({"device": "light.office_lamp", "action": "on"}, "turn on the office light"),
    ({"device": "Office Light", "room": "Office", "action": "on"}, "Turn on the office light"),
    ({}, "turn on the office light"),  # router gave no params; the text decides
])
def test_office_light_names_all_map_to_the_allowlisted_entity(params, text):
    a = plan_action("ha_device", False, params, text)
    assert (a.kind, a.params) == ("light", {"on": True})


@pytest.mark.parametrize("params,text", [
    ({"device": "kitchen light", "action": "on"}, "turn on the kitchen light"),
    ({"device": "light", "room": "office", "action": "on"}, "turn on the kitchen light"),  # text names another room
    ({"device": "bedroom lights", "room": "bedroom", "action": "off"}, "turn off the bedroom lights"),
    ({"device": "lights", "action": "on"}, "turn on the lights"),  # no room: not assumed to be the office
    ({"device": "fan", "room": "office", "action": "on"}, "turn on the office fan"),
])
def test_non_office_lights_and_other_devices_still_refused(params, text):
    assert plan_action("ha_device", False, params, text).kind == "say"


# ------------------------------------------------------------------ timer query intent (hands-free run bug)
@pytest.mark.parametrize("text", [
    "how long is left on the timer?", "how much time is left on my timer", "how long left on the timer",
    "what's the time remaining on the timer", "is my timer still running?", "check the timer",
])
def test_timer_question_never_sets_a_timer(text):
    # The router may hallucinate a duration (the live run got duration_s=3600); a question still only queries.
    for params in ({}, {"duration_s": 3600}, {"duration_s": 3600, "action": "set"}):
        a = plan_action("timer", False, params, text)
        assert (a.kind, a.params.get("action")) == ("timer", "query"), (text, params)


@pytest.mark.parametrize("text", ["what timers do I have", "list my timers", "which timers are running",
                                  "are there any timers"])
def test_timer_list_intent(text):
    a = plan_action("timer", False, {"duration_s": 60}, text)
    assert (a.kind, a.params.get("action")) == ("timer", "list")


def test_timer_cancel_and_set_still_work():
    assert plan_action("timer", False, {}, "cancel the timer").params == {"action": "cancel"}
    assert plan_action("timer", False, {"action": "query"}, "stop the timer").params == {"action": "cancel"}
    assert plan_action("timer", False, {"duration_s": 600}, "set a timer for ten minutes").params == {
        "action": "set", "duration_s": 600}
    # The router says query but the user clearly asked to set one: setting wins.
    assert plan_action("timer", False, {"duration_s": 600, "action": "query"},
                       "set a timer for ten minutes").params["action"] == "set"


def test_timer_manager_reports_remaining():
    tm = TimerManager(on_done=lambda label: None)
    tm.set(600, "pasta")
    tm.set(60)
    rem = tm.remaining()
    assert [label for label, _ in rem] == ["1 minute", "pasta"]  # soonest first
    assert 59 <= rem[0][1] <= 60 and 599 <= rem[1][1] <= 600
    tm.cancel_all()
    assert tm.remaining() == []
