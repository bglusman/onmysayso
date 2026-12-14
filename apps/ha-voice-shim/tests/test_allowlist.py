import json

from ha_voice_shim.allowlist import (ALLOWED_TOOLS, READ_ONLY_TOOLS, SCRIPT_WRITE_TOOLS, STATE_CHANGING_TOOLS, TARGET_KEYS,
                                      TARGETED_WRITE_TOOLS, filter_tools, vet_call)
from ha_voice_shim.translate import REFUSAL, from_openai_response, to_openai_request


def tool(name):
    return {"type": "function", "function": {"name": name, "description": "", "parameters": {}}}


def resp(name, args):
    return {"choices": [{"message": {"content": "", "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def test_offered_tools_are_filtered_to_the_allowlist():
    names = ["intent__HassTurnOn", "light__HassLightSet", "climate__HassClimateSetTemperature", "cover__HassOpenCover", "lock__LockUnlock", "media_player__HassSetVolume"]
    kept = [t["function"]["name"] for t in filter_tools([tool(n) for n in names])]
    assert kept == ["intent__HassTurnOn", "light__HassLightSet", "media_player__HassSetVolume"]


def test_no_lock_climate_cover_or_switch_tool_is_allowed():
    for bad in ("climate__HassClimateSetTemperature", "cover__HassOpenCover", "HassCloseCover", "HassLockUnlock", "todo__HassListAddItem",
                "intent__HassCancelAllTimers", "assist_satellite__broadcast", "media_player__play_media", "script__reboot_everything"):  # noqa: E501
        assert bad not in ALLOWED_TOOLS


def test_off_list_tool_call_is_dropped_and_refused():
    m = from_openai_response(resp("climate__HassClimateSetTemperature", {"name": "Thermostat", "temperature": 90}))
    assert "tool_calls" not in m and m["content"] == REFUSAL


def test_allowed_call_passes_through_as_dict_args():
    m = from_openai_response(resp("light__HassLightSet", {"name": "Kitchen", "brightness": 40}))
    assert m["tool_calls"] == [{"function": {"name": "light__HassLightSet", "arguments": {"name": "Kitchen", "brightness": 40}}}]


def test_turn_on_without_domain_is_forced_to_light_and_media_player():
    assert vet_call("intent__HassTurnOn", {"name": "Garage"})["domain"] == ["light", "media_player"]
    assert vet_call("intent__HassTurnOn", {"area": "Kitchen"})["domain"] == ["light", "media_player"]


def test_turn_on_with_switch_or_lock_domain_is_dropped():
    assert vet_call("intent__HassTurnOn", {"domain": ["switch"]}) is None
    assert vet_call("intent__HassTurnOff", {"domain": "lock"}) is None
    assert vet_call("intent__HassTurnOn", {"domain": ["light", "cover"]}) is None


def test_turn_on_light_domain_string_is_accepted():
    assert vet_call("intent__HassTurnOn", {"domain": "light", "area": "Kitchen"})["domain"] == ["light"]


def test_media_tool_with_foreign_domain_is_dropped():
    assert vet_call("media_player__HassSetVolume", {"domain": ["climate"], "volume_level": 5}) is None


def test_garbled_arguments_are_dropped():
    r = {"choices": [{"message": {"tool_calls": [{"function": {"name": "intent__HassTurnOn", "arguments": "{nope"}}]}}]}
    assert from_openai_response(r)["content"] == REFUSAL


def test_dropped_call_keeps_model_text_if_it_spoke():
    r = resp("lock__LockUnlock", {})
    r["choices"][0]["message"]["content"] = "Okay."
    assert from_openai_response(r) == {"role": "assistant", "content": "Okay."}


def test_request_translation_filters_tools_and_matches_tool_ids():
    body = {"model": "librarian", "tools": [tool("intent__HassTurnOn"), tool("cover__HassOpenCover")], "messages": [
        {"role": "system", "content": "HA prompt"},
        {"role": "user", "content": "it is dark"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "intent__HassTurnOn", "arguments": {"name": "Lamp"}}}]},
        {"role": "tool", "content": '{"success": true}'}]}
    out = to_openai_request(body, "Qwen")
    assert [t["function"]["name"] for t in out["tools"]] == ["intent__HassTurnOn"]
    assert out["messages"][0]["content"].endswith("HA prompt") and "Librarian" in out["messages"][0]["content"]
    assert out["messages"][2]["tool_calls"][0]["id"] == out["messages"][3]["tool_call_id"]
    assert json.loads(out["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"name": "Lamp"}
    assert out["stream"] is False and out["chat_template_kwargs"] == {"enable_thinking": False}


def test_request_without_allowed_tools_sends_none():
    out = to_openai_request({"tools": [tool("cover__HassOpenCover")], "messages": [{"role": "user", "content": "hi"}]}, "Q")
    assert "tools" not in out


def test_allowlist_is_exactly_the_reviewed_set_split_into_reads_and_writes():
    """Widening either set must be a deliberate edit here (reads broad, writes lights and media)."""
    assert READ_ONLY_TOOLS == {"homeassistant__GetLiveContext", "llm__GetDateTime", "todo__get_items"}
    assert TARGETED_WRITE_TOOLS == {
        "intent__HassTurnOn", "intent__HassTurnOff", "light__HassLightSet",
        "media_player__HassMediaPause", "media_player__HassMediaUnpause", "media_player__HassMediaNext",
        "media_player__HassMediaPrevious", "media_player__HassSetVolume", "media_player__HassSetVolumeRelative",
        "media_player__HassMediaPlayerMute", "media_player__HassMediaPlayerUnmute"}
    assert SCRIPT_WRITE_TOOLS == {"script__apple_tv_open_app"}
    assert ALLOWED_TOOLS == READ_ONLY_TOOLS | TARGETED_WRITE_TOOLS | SCRIPT_WRITE_TOOLS
    assert not READ_ONLY_TOOLS & STATE_CHANGING_TOOLS


def test_read_only_tools_pass_with_any_arguments_and_no_target():
    for name in READ_ONLY_TOOLS:
        assert vet_call(name, {}) == {}
        assert vet_call(name, {"anything": 1}) == {"anything": 1}


def test_live_context_is_offered_and_its_call_kept():
    assert [t["function"]["name"] for t in filter_tools([tool("homeassistant__GetLiveContext")])] == ["homeassistant__GetLiveContext"]
    m = from_openai_response(resp("homeassistant__GetLiveContext", {}))
    assert m["tool_calls"] == [{"function": {"name": "homeassistant__GetLiveContext", "arguments": {}}}]


def test_every_targeted_write_tool_needs_a_target():
    for name in TARGETED_WRITE_TOOLS:
        assert vet_call(name, {}) is None, name
        assert vet_call(name, {"volume_level": 5, "brightness": 50}) is None, name
        assert vet_call(name, {"name": "Lamp"}) is not None, name


def test_target_may_be_any_one_of_the_target_keys():
    for k in TARGET_KEYS:
        assert vet_call("light__HassLightSet", {k: "x", "brightness": 10}) is not None


def test_write_tools_are_never_climate_cover_lock_or_timer_tools():
    for bad in ("climate__HassClimateSetTemperature", "intent__HassSetPosition", "intent__HassStopMoving",
                "intent__HassCancelAllTimers", "intent__schedule_command", "assist_satellite__broadcast",
                "media_player__play_media", "media_player__search_media", "todo__HassListAddItem"):
        assert bad not in STATE_CHANGING_TOOLS and bad not in ALLOWED_TOOLS


def test_turn_on_off_without_any_target_is_dropped():
    """No name, area, floor or device_class would mean every light and media player in the house."""
    for tool_name in ("intent__HassTurnOn", "intent__HassTurnOff"):
        assert vet_call(tool_name, {}) is None
        assert vet_call(tool_name, {"domain": ["light"]}) is None


def test_turn_off_is_domain_scoped_too():
    assert vet_call("intent__HassTurnOff", {"name": "Garage"})["domain"] == ["light", "media_player"]
    assert vet_call("intent__HassTurnOff", {"name": "Garage", "domain": ["switch"]}) is None


def test_forcing_the_domain_keeps_every_other_argument():
    out = vet_call("intent__HassTurnOn", {"name": "Lamp", "area": "Kitchen", "floor": "Up", "device_class": "x"})
    assert out == {"name": "Lamp", "area": "Kitchen", "floor": "Up", "device_class": "x", "domain": ["light", "media_player"]}


def test_whole_conversation_history_is_forwarded_in_order():
    msgs = [{"role": "system", "content": "HA prompt"},
            {"role": "user", "content": "which lights are on in the kitchen"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "homeassistant__GetLiveContext", "arguments": {}}}]},
            {"role": "tool", "content": "kitchen spots: on"},
            {"role": "assistant", "content": "The kitchen spots are on."},
            {"role": "user", "content": "turn it off"}]
    out = to_openai_request({"messages": msgs, "tools": [tool("intent__HassTurnOff")]}, "Q")["messages"]
    roles = [m["role"] for m in out]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert [m["content"] for m in out if m["role"] == "user"] == ["which lights are on in the kitchen", "turn it off"]
    assert out[3]["content"] == "kitchen spots: on" and out[3]["tool_call_id"] == out[2]["tool_calls"][0]["id"]


def test_system_prompt_says_it_can_read_state_and_remember_and_never_denies_it():
    out = to_openai_request({"messages": [{"role": "system", "content": "HA prompt"}, {"role": "user", "content": "hi"}]}, "Q")
    sys_prompt = out["messages"][0]["content"].lower()
    assert "getlivecontext" in sys_prompt and "remember this conversation" in sys_prompt
    for denial in ("no memory", "cannot remember", "can't remember", "only control lights", "cannot read"):
        assert denial not in sys_prompt
