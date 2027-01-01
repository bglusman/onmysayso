"""Unit tests for ``onmysayso_tools.home`` (extracted home_assistant tool and 3-layer lock/cover gating)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pytest
from onmysayso_tools.ha import AllowlistError, HaClient, HaError, check_conversation
from onmysayso_tools.outcome import Changed, Failed, Looked, Untried
from onmysayso_tools.home import (
    HOME_NAME_LIMIT,
    HOME_TOOL,
    LOCK_DOMAINS,
    LOCK_WORDS,
    REFUSED_LOCKS,
    HomeTool,
    closest_name,
    home_schema,
    rewrite_with_name,
)

STATES = [
    {"entity_id": "sensor.garage_temp", "attributes": {"friendly_name": "Garage Temp"}},
    {"entity_id": "climate.hallway", "attributes": {"friendly_name": "Hallway Thermostat"}},
    {"entity_id": "light.office", "attributes": {"friendly_name": "Office Light"}},
    {"entity_id": "light.kitchen", "attributes": {"friendly_name": "Kitchen Light"}},
    {"entity_id": "cover.garage_door", "attributes": {"friendly_name": "Garage Door"}},
    {"entity_id": "cover.sunroom_shade", "attributes": {"friendly_name": "Sunroom Shade"}},
    {"entity_id": "lock.front_door", "attributes": {"friendly_name": "Front Door"}},
    {"entity_id": "camera.porch", "attributes": {"friendly_name": "Porch Cam"}},
    {"entity_id": "light.hidden", "attributes": {}},
]

NO_MATCH = {
    "response": {
        "response_type": "error",
        "data": {"code": "no_intent_match"},
        "speech": {"plain": {"speech": "Sorry, I couldn't understand that"}},
    }
}
NO_TARGETS = {
    "response": {
        "response_type": "error",
        "data": {"code": "no_valid_targets"},
        "speech": {"plain": {"speech": "No valid targets"}},
    }
}


class FakeHA(HaClient):
    """In-memory HaClient subclass that records every ``_req`` call without network I/O."""

    def __init__(
        self,
        *,
        states: list[dict[str, Any]] | None = None,
        replies: list[dict[str, Any]] | None = None,
        fail_states: Exception | None = None,
        fail_converse: Exception | None = None,
        dry_run: bool = False,
    ) -> None:
        super().__init__(token="ha-tok", url="http://127.0.0.1:18123", dry_run=dry_run)
        self._states = list(STATES if states is None else states)
        self._replies = iter(
            replies
            if replies is not None
            else [
                {
                    "response": {
                        "response_type": "action_done",
                        "speech": {"plain": {"speech": "Done"}},
                        "data": {"success": []},
                    }
                }
            ]
        )
        self._fail_states = fail_states
        self._fail_converse = fail_converse
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        self.requests.append((method, path, body))
        if method == "GET" and path == "/api/states":
            if self._fail_states is not None:
                raise self._fail_states
            return self._states
        if method == "POST" and path == "/api/template":
            return {}
        if self._fail_converse is not None:
            raise self._fail_converse
        return next(self._replies)


# -------------------------------------------------------------------- pure helpers (moved from skills.py)


def test_closest_name_and_rewrite_with_name() -> None:
    names = ["Hallway Thermostat", "Office Light", "Kitchen Light"]
    assert closest_name("what is the thermostat set to?", names) == "Hallway Thermostat"
    assert closest_name("turn on the office", names) == "Office Light"
    # Tie (both contain "light") -> None; zero overlap -> None.
    assert closest_name("turn on the light", names) is None
    assert closest_name("open the pod bay doors", names) is None
    assert closest_name("the of to in", names) is None

    assert rewrite_with_name("what is the thermostat set to?", "Hallway Thermostat") == (
        "what is the Hallway Thermostat set to?"
    )
    assert rewrite_with_name("turn on office light please", "Office Light") == "turn on Office Light please"
    assert rewrite_with_name("nothing matches here", "Office Light") == "nothing matches here"


def test_home_schema_puts_devices_at_end_with_stable_prefix() -> None:
    base = home_schema()
    assert base["type"] == "function"
    assert base["function"]["name"] == HOME_TOOL
    assert base["function"]["parameters"]["required"] == ["request"]
    with_devs = home_schema("Hallway Thermostat; Office Light")
    base_desc = base["function"]["description"]
    with_desc = with_devs["function"]["description"]
    assert with_desc.startswith(base_desc)
    assert with_desc.endswith("Devices: Hallway Thermostat; Office Light.")


# -------------------------------------------------------------------- refresh & background thread


def test_refresh_keeps_old_list_on_failure_and_caps_at_limit(caplog: pytest.LogCaptureFixture) -> None:
    ha = FakeHA()
    tool = HomeTool(ha)
    assert tool.refresh() == 6  # climate, 2 lights, 2 covers, 1 sensor; excludes lock, camera, unnamed
    before = list(tool.names)
    assert ("Hallway Thermostat", "climate") in before
    assert ("Garage Door", "cover") in before
    assert all(d not in ("lock", "camera") for _, d in before)

    ha._fail_states = HaError("ha-tok secret-details")
    with caplog.at_level(logging.WARNING):
        assert tool.refresh() == 0
    assert tool.names == before
    assert "HaError" in caplog.text
    assert "secret-details" not in caplog.text

    many = [{"entity_id": f"light.l{i:03d}", "attributes": {"friendly_name": f"Lamp {i:03d}"}} for i in range(300)]
    ha_many = FakeHA(states=many)
    tool_many = HomeTool(ha_many)
    assert tool_many.refresh() == HOME_NAME_LIMIT
    assert len(tool_many.names) == HOME_NAME_LIMIT


def test_start_refresh_runs_on_daemon_thread_and_stops_cleanly() -> None:
    ha = FakeHA()
    tool = HomeTool(ha)
    stop = threading.Event()
    th = tool.start_refresh(every=60.0, stop=stop)
    assert th.daemon is True
    deadline = time.monotonic() + 2.0
    while not tool.names and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(tool.names) == 6
    stop.set()
    th.join(timeout=2.0)
    assert not th.is_alive()


# -------------------------------------------------------------------- run behavior, truncation, retries, errors


def test_run_validates_request_truncates_and_handles_errors() -> None:
    ha = FakeHA(
        replies=[
            {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "OK"}}, "data": {}}},
            {"response": {"response_type": "error", "speech": {"plain": {"speech": "No such device"}}, "data": {}}},
        ]
    )
    tool = HomeTool(ha)

    for bad in ({}, {"request": ""}, {"request": "   "}, {"request": 123}, "not-a-dict"):
        out = tool.run(bad, allow_locks=True)  # type: ignore[arg-type]
        assert out == "error: missing argument(s) ['request']"
    assert ha.requests == []

    long_req = "turn on " + ("a" * 600)
    assert tool.run({"request": long_req}, allow_locks=True) == "done: OK"
    assert len(ha.requests) == 1
    sent_body = ha.requests[0][2]
    assert sent_body is not None and len(sent_body["text"]) == 500

    assert tool.run({"request": "turn on mystery"}, allow_locks=True) == "failed: No such device"

    ha_fail = FakeHA(fail_converse=HaError("sensitive-payload-and-token"))
    tool_fail = HomeTool(ha_fail)
    err_out = tool_fail.run({"request": "turn on office light"}, allow_locks=True)
    assert err_out == "error: Home Assistant did not answer: HaError"
    assert "sensitive-payload" not in err_out


@pytest.mark.parametrize("miss_reply", [NO_MATCH, NO_TARGETS])
def test_run_retries_once_on_name_miss_and_never_more_than_once(miss_reply: dict[str, Any]) -> None:
    ha = FakeHA(
        replies=[
            miss_reply,
            {"response": {"response_type": "query_answer", "speech": {"plain": {"speech": "It is 68"}}, "data": {}}},
        ]
    )
    tool = HomeTool(ha)
    tool.refresh()
    out = tool.run({"request": "what is the thermostat set to?"}, allow_locks=False)
    posts = [b["text"] for m, p, b in ha.requests if m == "POST" and p == "/api/conversation/process" and b is not None]
    assert posts == ["what is the thermostat set to?", "what is the Hallway Thermostat set to?"]
    assert out == "done: It is 68"

    # Never retries more than once even if second attempt also misses.
    ha2 = FakeHA(replies=[miss_reply, miss_reply, miss_reply])
    tool2 = HomeTool(ha2)
    tool2.refresh()
    out2 = tool2.run({"request": "what is the thermostat set to"}, allow_locks=False)
    posts2 = [b["text"] for m, p, b in ha2.requests if m == "POST" and p == "/api/conversation/process" and b is not None]
    assert len(posts2) == 2
    assert out2.startswith("failed:")


# -------------------------------------------------------------------- Layer 1: schema offer gating


def test_schema_hides_cover_and_lock_names_when_allow_locks_is_false() -> None:
    assert LOCK_DOMAINS == ("lock", "cover", "valve", "alarm_control_panel")
    ha = FakeHA()
    tool = HomeTool(ha)
    tool.refresh()

    restricted_desc = tool.schema(allow_locks=False)["function"]["description"]
    assert "Hallway Thermostat" in restricted_desc
    assert "Office Light" in restricted_desc
    assert "Kitchen Light" in restricted_desc
    assert "Garage Temp" in restricted_desc
    assert "Garage Door" not in restricted_desc
    assert "Sunroom Shade" not in restricted_desc

    full_desc = tool.schema(allow_locks=True)["function"]["description"]
    assert "Garage Door" in full_desc
    assert "Sunroom Shade" in full_desc
    assert "Hallway Thermostat" in full_desc


def test_restricted_lock_entity_in_ha_data_success_is_caught_when_locks_disallowed() -> None:
    ha = FakeHA()
    ha.converse = lambda *_a, **_kw: {  # type: ignore[method-assign]
        "ok": True,
        "speech": "Unlocked",
        "code": None,
        "data": {"success": [{"type": "entity", "id": "lock.front_door"}]},
    }
    tool = HomeTool(ha)
    tool.refresh()
    out = tool.run({"request": "check the hallway"}, allow_locks=False)
    assert out.startswith("failed:") and "restricted lock" in out
    # A non-entity record mentioning a lock id must NOT be miscounted as a restricted entity target.
    ha.converse = lambda *_a, **_kw: {  # type: ignore[method-assign]
        "ok": True,
        "speech": "Done",
        "code": None,
        "data": {"success": [{"type": "area", "id": "lock.front_door"}]},
    }
    assert tool.run({"request": "check the hallway"}, allow_locks=False) == "done: Done"


# -------------------------------------------------------------------- Layer 2: pre-screen (fail closed)


EXPECTED_LOCK_WORDS = (
    "lock", "unlock", "locked", "deadbolt", "door", "doors", "garage", "gate",
    "cover", "covers", "shutter", "shutters", "blind", "blinds", "curtain", "curtains",
    "awning", "open", "close", "shut", "valve", "valves",
)


def test_lock_words_constant_matches_design() -> None:
    assert set(EXPECTED_LOCK_WORDS) == set(LOCK_WORDS)


@pytest.mark.parametrize("word", EXPECTED_LOCK_WORDS)
def test_prescreen_refuses_every_lock_word_without_calling_ha(word: str) -> None:
    ha = FakeHA()
    tool = HomeTool(ha)
    tool.refresh()
    ha.requests.clear()

    out = tool.run({"request": f"please check the {word} now"}, allow_locks=False)
    assert out == REFUSED_LOCKS
    assert ha.requests == []


def test_prescreen_refuses_cover_friendly_name_without_calling_ha_and_allows_when_permitted() -> None:
    ha = FakeHA(
        replies=[
            {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Raised"}}, "data": {}}},
            {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Opened"}}, "data": {}}},
            {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Light on"}}, "data": {}}},
        ]
    )
    tool = HomeTool(ha)
    tool.refresh()
    ha.requests.clear()

    # Full cover friendly name ("Sunroom Shade") uses no words from LOCK_WORDS -> still refused.
    assert tool.run({"request": "raise the sunroom shade"}, allow_locks=False) == REFUSED_LOCKS
    # Partial unique token overlap ("shade") with exposed cover -> still refused.
    assert tool.run({"request": "raise the shade"}, allow_locks=False) == REFUSED_LOCKS
    # Zero HA conversation calls on refusals.
    assert ha.requests == []

    # With allow_locks=True, both cover name and lock words pass through to HA.
    assert tool.run({"request": "raise the sunroom shade"}, allow_locks=True) == "done: Raised"
    assert tool.run({"request": "open the garage door"}, allow_locks=True) == "done: Opened"
    assert len(ha.requests) == 2

    # Normal light request with allow_locks=False still reaches HA.
    assert tool.run({"request": "turn on the kitchen light"}, allow_locks=False) == "done: Light on"
    assert len(ha.requests) == 3


def test_prescreen_allows_kitchen_light_even_when_kitchen_cover_exists() -> None:
    states = [
        {"entity_id": "light.kitchen", "attributes": {"friendly_name": "Kitchen Light"}},
        {"entity_id": "cover.kitchen_shade", "attributes": {"friendly_name": "Kitchen Shade"}},
    ]
    ha = FakeHA(
        states=states,
        replies=[
            {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Kitchen light on"}}, "data": {}}}
        ],
    )
    tool = HomeTool(ha)
    tool.refresh()
    ha.requests.clear()

    assert tool.run({"request": "turn on the kitchen light"}, allow_locks=False) == "done: Kitchen light on"
    assert len(ha.requests) == 1
    assert tool.run({"request": "raise the kitchen shade"}, allow_locks=False) == REFUSED_LOCKS
    assert len(ha.requests) == 1


# -------------------------------------------------------------------- Layer 3: post-check detection


@pytest.mark.parametrize("entity_id", ["lock.front_door", "cover.garage_door"])
def test_postcheck_warns_without_leaking_and_fails_on_restricted_target(
    entity_id: str, caplog: pytest.LogCaptureFixture
) -> None:
    reply = {
        "response": {
            "response_type": "action_done",
            "speech": {"plain": {"speech": "Activated secret latch"}},
            "data": {
                "success": [
                    {"name": "Target", "type": "entity", "id": entity_id},
                    {"name": "Hallway", "type": "area", "id": "hallway"},
                ]
            },
        }
    }
    ha = FakeHA(replies=[reply])
    tool = HomeTool(ha)
    with caplog.at_level(logging.WARNING):
        out = tool.run({"request": "trigger the hallway entry"}, allow_locks=False)

    assert out.startswith("failed:")
    assert "do not retry" in out.lower()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "home_lock_bypass" in r.getMessage()]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert "1" in msg
    assert entity_id not in msg
    assert "hallway entry" not in msg
    assert "secret latch" not in msg


def test_postcheck_allows_light_targets_and_allows_locks_when_permitted(caplog: pytest.LogCaptureFixture) -> None:
    light_reply = {
        "response": {
            "response_type": "action_done",
            "speech": {"plain": {"speech": "Turned on"}},
            "data": {"success": [{"name": "Kitchen Light", "type": "entity", "id": "light.kitchen"}]},
        }
    }
    lock_reply = {
        "response": {
            "response_type": "action_done",
            "speech": {"plain": {"speech": "Unlocked"}},
            "data": {"success": [{"name": "Front Door", "type": "entity", "id": "lock.front_door"}]},
        }
    }
    ha = FakeHA(replies=[light_reply, lock_reply])
    tool = HomeTool(ha)
    with caplog.at_level(logging.WARNING):
        assert tool.run({"request": "turn on the kitchen light"}, allow_locks=False) == "done: Turned on"
        assert tool.run({"request": "unlock the front door"}, allow_locks=True) == "done: Unlocked"
    assert "home_lock_bypass" not in caplog.text


# -------------------------------------------------------------------- HaClient.converse guard


def test_check_conversation_pins_exact_path_and_agent_and_converse_extracts_targets() -> None:
    check_conversation("/api/conversation/process", "conversation.home_assistant")
    for bad_path, bad_agent in (
        ("/api/conversation/process", "conversation.librarian"),
        ("/api/services/lock/unlock", "conversation.home_assistant"),
        ("/api/conversation/process/", "conversation.home_assistant"),
    ):
        with pytest.raises(AllowlistError):
            check_conversation(bad_path, bad_agent)

    ha = FakeHA(
        replies=[
            {
                "response": {
                    "response_type": "action_done",
                    "speech": {"plain": {"speech": "Done"}},
                    "data": {
                        "code": None,
                        "success": [
                            {"type": "entity", "id": "light.office"},
                            {"type": "area", "id": "office"},
                        ],
                    },
                }
            }
        ]
    )
    res = ha.converse("turn on office light")
    assert res["ok"] is True
    assert res["speech"] == "Done"
    assert res["targets"] == ["light.office"]
    assert ha.requests == [
        (
            "POST",
            "/api/conversation/process",
            {"text": "turn on office light", "language": "en", "agent_id": "conversation.home_assistant"},
        )
    ]

    dry = FakeHA(dry_run=True)
    dry_res = dry.converse("turn on office light")
    assert dry_res["ok"] is True and dry_res["targets"] == []
    assert dry.requests == [] and len(dry.calls) == 1


def test_refresh_screens_restricted_names_it_never_offers() -> None:
    states = [
        {"entity_id": "lock.front_bolt", "attributes": {"friendly_name": "Front Bolt"}},
        {"entity_id": "person.alex", "attributes": {"friendly_name": "Alex"}},
        {"entity_id": "device_tracker.phone", "attributes": {"friendly_name": "Sam phone"}},
        {"entity_id": "light.alex_lamp", "attributes": {"friendly_name": "Alex lamp"}},
    ]
    ha = FakeHA(states=states)
    tool = HomeTool(ha)
    tool.refresh()
    for request in ("turn off the front bolt", "release the front bolt"):
        assert tool.run({"request": request}, allow_locks=False).startswith("refused"), request
    for request in ("where is Alex", "where is Sam's phone"):
        assert tool.run({"request": request}, allow_locks=False, allow_people=False).startswith("refused"), request
    assert [r for r in ha.requests if r[0] == "POST" and r[1] != "/api/template"] == []
    assert not tool.run({"request": "turn on the Alex lamp"}, allow_locks=False, allow_people=False).startswith("refused")
    assert tool.run({"request": "is Alex near the lamp"}, allow_locks=False, allow_people=False).startswith("refused")
    both = {"request": "turn on the Alex lamp and find Alex"}
    assert tool.run(both, allow_locks=False, allow_people=False).startswith("refused")
    description = tool.schema(allow_locks=True)["function"]["description"]
    assert "Alex lamp" in description and "Front Bolt" not in description and "Sam phone" not in description


GUARDED_STATES = [
    {"entity_id": "alarm_control_panel.house", "attributes": {"friendly_name": "House Alarm"}},
    {"entity_id": "alarm_control_panel.shed", "attributes": {"friendly_name": "Night Watch"}},
    {"entity_id": "valve.main", "attributes": {"friendly_name": "Water Main"}},
    {"entity_id": "light.office", "attributes": {"friendly_name": "Office Light"}},
]
# Who has no right to locks: an adult without it (also an unproven voice on an adult's device), and a child or teen.
NO_LOCKS = [pytest.param(True, id="adult-or-unproven-voice"), pytest.param(False, id="child-or-teen")]


@pytest.mark.parametrize("allow_people", NO_LOCKS)
@pytest.mark.parametrize("request_", [
    "disarm the alarm", "turn off the alarm", "switch the alarms off", "disarm", "is it armed", "arm the house",
    "turn off night watch", "switch off the water main", "turn off the valve", "set an alarm for away",
    "turn off the alarm in 5 minutes", "turn off the alarm clock and the alarm", "rearm it", "unarm it",
])
def test_the_alarm_and_valves_need_the_right_to_locks(request_: str, allow_people: bool) -> None:
    ha = FakeHA(states=GUARDED_STATES)
    tool = HomeTool(ha)
    tool.refresh()
    ha.requests.clear()
    assert tool.run({"request": request_}, allow_locks=False, allow_people=allow_people).startswith("refused")
    assert ha.requests == []
    assert tool.about_locks(request_)
    assert tool.run({"request": request_}, allow_locks=True, allow_people=True) == "done: Done"


@pytest.mark.parametrize("request_", [
    "set an alarm for 7", "set an alarm for seven tomorrow", "set me an alarm in 10 minutes", "turn off the alarm clock",
    "cancel my 7 am alarm", "stop the wake-up alarm", "set a timer for 10 minutes", "turn off the house lights",
    "turn on the office light",
])
def test_alarm_clocks_timers_and_lights_need_no_right_to_locks(request_: str) -> None:
    tool = HomeTool(FakeHA(states=[*GUARDED_STATES, {"entity_id": "alarm_control_panel.a", "attributes": {"friendly_name": "Alarm"}}]))
    tool.refresh()
    assert not tool.about_locks(request_)


@pytest.mark.parametrize(("panel", "request_", "refused"), [
    ("Home", "turn on the home theater", False), ("Home", "I'm home", False), ("House", "turn off the house lights", False),
    ("Home", "turn off home", True), ("House", "switch off the house", True), ("House", "turn off the main lights", False),
    ("House", "turn off the main", True), ("House", "turn off the water main now", True),
])
def test_a_word_said_of_anything_means_the_panel_or_valve_only_on_its_own(panel: str, request_: str, refused: bool) -> None:
    tool = HomeTool(FakeHA(states=[
        {"entity_id": "alarm_control_panel.a", "attributes": {"friendly_name": panel}},
        {"entity_id": "valve.main", "attributes": {"friendly_name": "Water Main"}},
        {"entity_id": "light.office", "attributes": {"friendly_name": "Office Light"}},
    ]))
    tool.refresh()
    assert tool.about_locks(request_) is refused


def test_who_may_open_locks_but_not_ask_about_people_is_still_not_told_about_the_alarm() -> None:
    tool = HomeTool(FakeHA(states=GUARDED_STATES))
    tool.refresh()
    assert tool.run({"request": "what about night watch"}, allow_locks=True, allow_people=False).startswith("refused")


@pytest.mark.parametrize("entity", ["alarm_control_panel.house", "valve.main"])
def test_an_alarm_or_valve_that_home_assistant_says_it_changed_is_reported(entity: str) -> None:
    ha = FakeHA()
    ha.converse = lambda *_a, **_kw: {"ok": True, "speech": "Done", "code": None, "targets": [entity]}  # type: ignore[method-assign]
    tool = HomeTool(ha)
    tool.refresh()
    assert tool.run({"request": "goodnight"}, allow_locks=False).startswith("failed: a restricted")


def test_a_sensor_named_after_a_person_is_kept_from_guests_in_every_way() -> None:
    states = [
        {"entity_id": "person.alex", "attributes": {"friendly_name": "Alex"}},
        {"entity_id": "sensor.alex_phone_battery", "state": "41", "attributes": {"friendly_name": "Alex Phone Battery"}},
        {"entity_id": "media_player.alex_phone", "attributes": {"friendly_name": "Alex Phone"}},
        {"entity_id": "camera.porch", "attributes": {"friendly_name": "Porch camera"}},
        {"entity_id": "sensor.porch_temperature", "state": "7", "attributes": {"friendly_name": "Porch Temperature"}},
    ]
    ha = FakeHA(states=states)
    tool = HomeTool(ha)
    tool.refresh()
    guest = {"allow_locks": False, "allow_people": False}
    for request in ("what is Alex's phone battery", "what is the Alex Phone Battery", "read the battery of the Alex phone"):
        assert tool.run({"request": request}, **guest).startswith("refused"), request
    assert "Alex Phone Battery" not in tool.schema(**guest)["function"]["description"]
    assert ("Alex Phone Battery", "__blocked__") in tool.target_screening_names(**guest)
    assert tool.read_state_if_offered("sensor.alex_phone_battery", **guest) is None  # a program reads it no more than a request
    # A sensor of a place is no question about a person, also when a camera has the same word; and the household is told both.
    assert not tool.run({"request": "what is the porch temperature"}, **guest).startswith("refused")
    assert "Porch Temperature" in tool.schema(**guest)["function"]["description"]
    assert not tool.run({"request": "what is the Alex Phone Battery"}, allow_locks=False, allow_people=True).startswith("refused")


def test_the_second_try_with_the_whole_name_is_checked_for_people_as_well() -> None:
    asked: list[str] = []

    class Ha:
        def converse(self, request: str) -> dict[str, object]:
            asked.append(request)
            return {"ok": False, "code": "no_intent_match", "speech": "", "targets": []}

    tool = HomeTool(Ha())  # type: ignore[arg-type]
    tool.names, tool.screen_names = [("Alex Phone Battery", "sensor")], [("Alex", "person")]
    assert tool.run({"request": "what is the phone battery"}, allow_locks=False, allow_people=False).startswith("refused")
    assert asked == ["what is the phone battery"]  # Home Assistant found nothing, and is not told whose it could be


def test_nothing_restricted_is_forwarded_before_the_names_are_known() -> None:
    ha = FakeHA(fail_states=HaError("still booting"))
    tool = HomeTool(ha)
    assert tool.refresh() == 0
    assert tool.run({"request": "is Alex home"}, allow_locks=False, allow_people=False).startswith("refused")
    assert [r for r in ha.requests if r[0] == "POST" and r[1] != "/api/template"] == []
    ha._fail_states = None
    assert not tool.run({"request": "turn on the office light"}, allow_locks=False).startswith("refused")


def test_a_result_says_what_happened_in_words_the_core_can_use() -> None:
    class Answers:
        def converse(self, text: str) -> dict[str, Any]:
            return {"ok": "fail" not in text, "changed": "turn" in text, "speech": "x", "targets": []}
    tool = HomeTool(Answers())  # type: ignore[arg-type]
    tool.names = [("Office Lights", "light"), ("Office", "switch"), ("Bedroom Fan", "fan")]

    def run(request: str, **kw: Any) -> Any:
        return tool.run({"request": request, **kw}, allow_locks=True)
    done = run("turn off the office lights and the bedroom fan")
    assert isinstance(done, Changed) and done.tell(lambda n: True) == "the office lights and the bedroom fan did change"
    failed = run("fail to dim the office lights")
    assert isinstance(failed, Failed) and failed.tell(lambda n: True) == "that didn't work for the office lights"
    assert failed.tell(lambda n: False) == "that didn't work" == run("fail to dim the porch light").tell(lambda n: True)
    assert run("fail at the bedroom fan").tell(lambda n: True) == "that didn't work for the bedroom fan"
    assert isinstance(run("is the bedroom fan on"), Looked)


def test_a_part_that_did_not_change_is_told_and_named_only_when_offered() -> None:
    class Partly:
        failed, targets = ["Bedroom Fan"], ["light.office"]

        def converse(self, text: str) -> dict[str, Any]:
            return {"ok": True, "changed": True, "speech": "Turned off", "targets": self.targets, "failed": self.failed}
    ha = Partly()
    tool = HomeTool(ha)  # type: ignore[arg-type]
    tool.names, tool.screen_names = [("Office Lights", "light"), ("Bedroom Fan", "fan"), ("Side Gate", "cover")], []

    def run() -> Any:
        return tool.run({"request": "all off"}, allow_locks=False)
    out = run()
    assert isinstance(out, Failed) and not isinstance(out, Untried) and out.startswith("failed: the bedroom fan didn't change, but the rest did.")
    assert out.tell(lambda n: True) == "the bedroom fan didn't change, but the rest did"
    assert out.tell(lambda n: False) == "part of that didn't change, but the rest did"
    ha.failed = ["Side Gate"]
    assert "ate" not in run().split("change")[0] and run().tell(lambda n: True) == "part of that didn't change, but the rest did"
    ha.targets = []
    assert run().tell(lambda n: True) == "that didn't change"


def test_retry_on_miss_false_never_rewrites_to_another_device() -> None:
    class MissThenSwitch:
        def __init__(self) -> None:
            self.asked: list[str] = []

        def converse(self, text: str) -> dict[str, Any]:
            self.asked.append(text)
            if "Socket" in text:
                return {"ok": True, "changed": True, "speech": "Turned off socket", "targets": ["switch.porch_socket"]}
            return {"ok": False, "changed": False, "speech": "No valid targets", "code": "no_valid_targets", "targets": []}

    ha = MissThenSwitch()
    tool = HomeTool(ha)  # type: ignore[arg-type]
    tool.names = [("Porch", "light"), ("Porch Light Socket", "switch")]
    tool.screen_names = []

    out = tool.run(
        {"request": "turn off the Porch light"},
        allow_locks=True,
        allow_people=True,
        retry_on_miss=False,
    )
    assert isinstance(out, Untried)
    assert ha.asked == ["turn off the Porch light"]

    # Default retry_on_miss=True retains existing rewrite behaviour for callers that allow it.
    ha.asked.clear()
    out_retry = tool.run({"request": "turn off the Porch light"}, allow_locks=True, allow_people=True)
    assert isinstance(out_retry, Changed)
    assert ha.asked == ["turn off the Porch light", "turn off the Porch Light Socket"]
