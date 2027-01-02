"""Comprehensive tests for light_parser, light_skill, and the evals/lights suite."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest
from evals.lights.fake_home import FakeHome
from evals.lights.run import FakeDecisionClient, run_eval
from onmysayso_tools.form import OPEN_FORM_TTL_S, ChoiceQuestion, FormKey, HandOn
from onmysayso_tools.ha import Device
from onmysayso_tools.home import HOME_TOOL, RESTRICTED_AFFECTED, HomeTool
from onmysayso_tools.light_parser import parse_light_turn, parse_target_answer
from onmysayso_tools.light_skill import LIGHT_FORM, LIGHTS_SKILL, MISSED_VALUE, LightSkill, LightTurnEnv
from onmysayso_tools.outcome import Changed
from onmysayso_tools.skill_spec import SkillRegistry
from onmysayso_voice.speakerid.access import Cap


class _RecordingDecision:
    """Mock MultiChoiceClient supporting the batched decision schema (per-light target_* action + intent)."""

    def __init__(
        self,
        reply: Mapping[str, str | None],
        *,
        pick_lights: tuple[str, ...] | None = None,
        light_actions: Mapping[str, str] | None = None,
        change_now: str | None = "now",
        only_lights: str | None = "only_lights",
    ) -> None:
        self.reply = dict(reply)
        self.pick_lights = pick_lights
        self.light_actions = dict(light_actions) if light_actions is not None else None
        self.change_now = change_now
        self.only_lights = only_lights
        self.calls: list[dict[str, ChoiceQuestion]] = []

    def choose_many(
        self,
        questions: Mapping[str, ChoiceQuestion],
        _state: Mapping[str, Any],
    ) -> Mapping[str, str | None]:
        self.calls.append(dict(questions))
        out: dict[str, str | None] = {}
        raw_act = self.reply.get("action")
        per_light_act = "set" if raw_act == "brightness" else raw_act
        for k, q in questions.items():
            if k in self.reply:
                out[k] = self.reply[k]
            elif k == "change_now":
                out[k] = self.change_now
            elif k == "only_lights":
                out[k] = self.only_lights
            elif k.startswith("target_"):
                if self.light_actions is not None:
                    matched = next((act for n, act in self.light_actions.items() if f"'{n}'" in q.instructions), "not_meant")
                    out[k] = matched
                elif self.pick_lights is not None and isinstance(per_light_act, str):
                    out[k] = per_light_act if any(f"'{n}'" in q.instructions for n in self.pick_lights) else "not_meant"
                else:
                    out[k] = "not_meant"
            else:
                out[k] = None
        return out


def _env(
    home: FakeHome,
    *,
    device: str = "dev_a",
    person: str = "person_a",
    room: str | None = None,
    allowed_rooms: frozenset[str] | None = None,
    decision_client: Any = None,
) -> LightTurnEnv:
    return LightTurnEnv(
        key=FormKey(device, person),
        devices=home.offered_devices(),
        screening_names=home.screening_names(),
        dispatch=home.dispatch,
        room=room,
        allowed_rooms=allowed_rooms,
        device_rooms=home.device_rooms,
        read_state=home.read_state,
        decision_client=decision_client,
    )


def test_lights_skill_declaration_matches_existing_security_contract() -> None:
    assert LIGHTS_SKILL.name == "lights"
    assert LIGHTS_SKILL.tool == HOME_TOOL
    assert LIGHTS_SKILL.run is None
    assert LIGHTS_SKILL.form is LIGHT_FORM
    assert LIGHTS_SKILL.cap is Cap.DEVICE_CONTROL
    assert LIGHTS_SKILL.changes is True
    assert LIGHTS_SKILL.egress is False
    assert LIGHTS_SKILL.allow_private is False
    assert LIGHTS_SKILL.allow_guest is False
    assert LIGHTS_SKILL.allow_child is False
    assert LIGHTS_SKILL.retry_on_miss is False
    assert LIGHT_FORM.allow_chat_model is False
    reg = SkillRegistry((LIGHTS_SKILL,))
    assert reg.get("lights") is LIGHTS_SKILL


def test_evals_lights_passes_with_fake_decision_model() -> None:
    summary = run_eval(decision_client=FakeDecisionClient())
    assert summary.total == 287
    # All non-hard cases (including talk and round2) pass; hard cases are reported honestly without single-sentence tuning.
    orig = [f for f in summary.failures if not str(f["category"]).startswith("hard_")]
    assert orig == [], orig
    assert summary.asked >= 2
    assert summary.handed_over >= 30


def test_decision_model_receives_batched_open_choices_and_never_restricted_names() -> None:
    home = FakeHome()
    client = _RecordingDecision({"action": "on"}, pick_lights=("Den Spots",))
    skill = LightSkill()
    resp = skill.handle("den lights", _env(home, decision_client=client))
    assert resp.kind == "done"
    assert resp.requests_sent == ("turn on the Den Spots",)
    assert len(client.calls) == 1
    assert {"change_now", "only_lights", "amount", "colour_choice"} <= set(client.calls[0])
    assert "action" not in client.calls[0]
    target_qs = {k: q for k, q in client.calls[0].items() if k.startswith("target_")}
    assert len(target_qs) == 9
    assert len(client.calls[0]) == 4 + 9
    expected_opts = {"not_meant", "on", "off", "brighter", "dimmer", "set", "colour", "warmer", "cooler", "unclear"}
    assert all(expected_opts <= set(q.options) for q in target_qs.values())

    # Unclear action + unclear target ("lights please") -> ALL questions packed into ONE choose_many request,
    # and no restricted/non-light/duplicate device is ever offered as a target_* question.
    home3 = FakeHome()
    client3 = _RecordingDecision({"action": "on"}, pick_lights=("Den Spots",))
    resp3 = skill.handle("lights please", _env(home3, decision_client=client3))
    assert len(client3.calls) == 1
    assert {"change_now", "only_lights", "amount", "colour_choice"} <= set(client3.calls[0])
    target_instructions = " | ".join(
        q.instructions for k, q in client3.calls[0].items() if k.startswith("target_")
    )
    assert "Office Lamp" in target_instructions
    assert "Den Spots" in target_instructions
    for forbidden in (
        "Front Door", "Garage Door", "Entry Camera", "Front Door Light",
        "Alarm Status Light", "Patio Light", "Attic Bulb", "Hall Fan", "Porch Plug",
    ):
        assert forbidden not in target_instructions
    # Nobody said a word that tells the Den Spots from the other lights: a pick alone switches nothing.
    assert resp3.kind != "done" and resp3.requests_sent == ()


def test_decision_model_cannot_inject_invented_or_ungrounded_target() -> None:
    home = FakeHome()
    # Invented target key/name ignored; never reaches HA or offers unrelated lights.
    client = _RecordingDecision({"action": "on", "target_999": "Secret Vault Light"}, pick_lights=())
    skill = LightSkill()
    resp = skill.handle("turn on the vault light", _env(home, decision_client=client))
    assert resp.kind == "handon" and resp.handon_reason == "unknown_target"
    assert home.requests == []

    # Grounding guard: user asked for "cellar", model picked "Office Lamp" -> refused!
    client2 = _RecordingDecision({"action": "on"}, pick_lights=("Office Lamp",))
    resp2 = skill.handle("turn on the cellar light", _env(home, decision_client=client2))
    assert resp2.kind == "handon"
    assert resp2.handon_reason in ("ungrounded_pick", "unknown_place")
    assert home.requests == []


def test_followup_ttl_just_under_and_past_minute_and_device_isolation() -> None:
    now = [100.0]
    home = FakeHome()
    skill = LightSkill(clock=lambda: now[0])

    # Turn 1 on dev_a / person_a
    r1 = skill.handle("dim the office lamp", _env(home, device="dev_a", person="person_a"))
    assert r1.kind == "done"
    assert r1.requests_sent == ("set the Office Lamp brightness to 30 percent",)

    # Different device or person cannot hijack the follow-up
    r_other_dev = skill.handle("a bit more", _env(home, device="dev_b", person="person_a"))
    assert r_other_dev.kind == "handon"
    r_other_person = skill.handle("a bit more", _env(home, device="dev_a", person="person_b"))
    assert r_other_person.kind == "handon"

    # Just under 60s -> works!
    now[0] = 159.0
    r2 = skill.handle("a bit more", _env(home, device="dev_a", person="person_a"))
    assert r2.kind == "done"
    assert r2.requests_sent == ("set the Office Lamp brightness to 20 percent",)

    # Past 60s -> expires!
    now[0] += OPEN_FORM_TTL_S + 0.1
    r3 = skill.handle("a bit more", _env(home, device="dev_a", person="person_a"))
    assert r3.kind == "handon"


def test_also_and_two_clause_undo_restore_all_changed_lights() -> None:
    home = FakeHome()
    skill = LightSkill()

    # "turn on the hall light" then "and the porch too" then "undo that" -> restores both!
    r1 = skill.handle("turn on the hall light", _env(home))
    assert r1.kind == "done"
    r2 = skill.handle("and the porch too", _env(home))
    assert r2.kind == "done"
    home.requests.clear()
    r3 = skill.handle("undo that", _env(home))
    assert r3.kind == "done"
    assert "turn off the Hall Light" in r3.requests_sent
    assert "turn off the Porch Light" in r3.requests_sent

    # Two verbs in one sentence -> outside code shapes (hands on without model), model handles & undo restores both!
    home2 = FakeHome()
    skill2 = LightSkill()
    assert skill2.handle("turn on the hall light and turn off the office lamp", _env(home2)).kind == "handon"
    assert home2.requests == []
    r4 = skill2.handle("turn on the hall light and turn off the office lamp", _env(home2, decision_client=FakeDecisionClient()))
    assert r4.kind == "done"
    assert r4.requests_sent == ("turn on the Hall Light", "turn off the Office Lamp")
    home2.requests.clear()
    r5 = skill2.handle("undo that", _env(home2))
    assert r5.kind == "done"
    assert "turn off the Hall Light" in r5.requests_sent
    assert "turn on the Office Lamp at 50 percent brightness and 3500 kelvin" in r5.requests_sent


def test_mixed_capability_partial_failure_and_restricted_stop() -> None:
    home = FakeHome()
    skill = LightSkill()
    # Kitchen Ceiling Light has no colour; Kitchen Strip has full colour.
    resp = skill.handle("set the kitchen lights to blue", _env(home))
    assert resp.kind == "partial"
    assert resp.requests_sent == ("set the Kitchen Strip light to blue",)
    assert "Kitchen Strip" in resp.spoken
    assert "doesn't support colour" in resp.spoken

    # Restricted bypass stops immediately and does not run second target!
    calls: list[str] = []

    def _restricted_dispatch(args: dict[str, Any]) -> str:
        calls.append(str(args["request"]))
        return RESTRICTED_AFFECTED

    env = LightTurnEnv(
        key=FormKey("dev_a", "person_a"),
        devices=home.offered_devices(),
        screening_names=home.screening_names(),
        dispatch=_restricted_dispatch,
        device_rooms=home.device_rooms,
        read_state=home.read_state,
        decision_client=FakeDecisionClient(),
    )
    # Restricted bypass stops immediately before a second action plan runs!
    resp2 = skill.handle("turn off the office lamp and turn on the hall light", env)
    assert resp2.kind == "failed"
    assert len(calls) == 1
    assert "not allowed to change" in resp2.spoken.lower()


def test_in_here_without_room_asks_instead_of_switching_all() -> None:
    home = FakeHome()
    skill = LightSkill()
    resp = skill.handle("turn off the lights in here", _env(home, room=None))
    assert resp.kind == "ask"
    assert home.requests == []


def test_handon_log_never_records_spoken_words(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    home = FakeHome()
    skill = LightSkill()
    phrase = "turn off the office lamp when my very secret guest arrives"
    # Without a model: code hands on and logs no spoken words.
    resp_no_model = skill.handle(phrase, _env(home))
    assert resp_no_model.kind == "handon" and home.requests == []
    # With a model: decision returns timed_or_conditional and logs no spoken words.
    resp = skill.handle(phrase, _env(home, decision_client=FakeDecisionClient()))
    assert resp.kind == "handon"
    assert resp.handon_reason == "timed_or_conditional"
    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "form_handon form=lights reason=timed_or_conditional count=1" in joined
    assert "secret guest" not in joined


def test_real_home_tool_gated_dispatch_integration() -> None:
    class _FakeHaClient:
        def __init__(self) -> None:
            self.conversed: list[str] = []

        def exposed_devices(self, limit: int = 150) -> list[Any]:
            return list(FakeHome().devices)[:limit]

        def restricted_names(self) -> list[tuple[str, str]]:
            return [("Front Door", "lock"), ("Garage Door", "cover"), ("Entry Camera", "camera")]

        def state(self, entity_id: str) -> dict[str, Any]:
            return FakeHome().read_state(entity_id) or {}

        def converse(self, text: str) -> dict[str, Any]:
            self.conversed.append(text)
            return {"ok": True, "changed": True, "speech": "Done", "targets": ["light.office_lamp"]}

    ha = _FakeHaClient()
    home = HomeTool(ha)  # type: ignore[arg-type]
    home.refresh()
    env = LightTurnEnv(
        key=FormKey("dev_a", "person_a"),
        devices=tuple(home.devices),
        screening_names=tuple(home.target_screening_names(allow_locks=False, allow_people=False)),
        dispatch=lambda args: home.run(args, allow_locks=False, allow_people=False, retry_on_miss=False),
        device_rooms=FakeHome().device_rooms,
        read_state=ha.state,
    )
    skill = LightSkill()
    resp = skill.handle("set the office lamp to 40%", env)
    assert resp.kind == "done"
    assert ha.conversed == ["set the Office Lamp brightness to 40 percent"]

    # Unconfirmed HA reply (ok=True, changed=False) must NOT say "Turned on" or "done"!
    ha.converse = lambda _text: {"ok": True, "changed": False, "speech": "Already on", "targets": []}  # type: ignore[method-assign]
    resp2 = skill.handle("turn on the hall light", env)
    assert resp2.kind == "failed"
    assert "didn't change" in resp2.spoken.lower()


def test_parse_light_turn_and_target_answer_edge_cases() -> None:
    assert isinstance(parse_light_turn("turn off the office lamp in ten minutes"), HandOn)
    assert isinstance(parse_light_turn("turn on the office lamp when I get home"), HandOn)
    assert parse_light_turn("don't turn off the kitchen light") == HandOn("negated")
    home = FakeHome()
    skill = LightSkill()
    assert skill.handle("turn off the office lamp and cook dinner", _env(home)).kind == "handon"
    assert skill.handle("turn off the office lamp and cook dinner", _env(home, decision_client=FakeDecisionClient())).handon_reason == "compound_non_light"
    assert skill.handle("turn off the office lamp in ten minutes", _env(home, decision_client=FakeDecisionClient())).handon_reason == "timed_or_conditional"
    assert parse_target_answer("the first one", ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) == ("Bedroom Desk Lamp",)
    assert parse_target_answer("the other one", ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) == ("Bedroom Floor Lamp",)
    assert parse_target_answer("floor", ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) == ("Bedroom Floor Lamp",)
    assert parse_target_answer("both", ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) == ("Bedroom Desk Lamp", "Bedroom Floor Lamp")
    assert parse_target_answer("cancel", ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) == "cancel"
    assert parse_target_answer("purple", ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) is None


def test_disambiguation_answer_does_not_hand_over_and_second_clause_partial() -> None:
    home = FakeHome(fail_targets={"Hall Light"})
    skill = LightSkill()
    r1 = skill.handle("turn on the bedroom lamp", _env(home))
    assert r1.kind == "ask"
    assert r1.asked_candidates == ("Bedroom Desk Lamp", "Bedroom Floor Lamp")
    r2 = skill.handle("desk", _env(home))
    assert r2.kind == "done"
    assert r2.requests_sent == ("turn on the Bedroom Desk Lamp",)

    # Two verbs: code hands on; model runs both and reports partial naming what didn't happen.
    assert skill.handle("turn on the office lamp and turn on the hall light", _env(home)).kind == "handon"
    r3 = skill.handle("turn on the office lamp and turn on the hall light", _env(home, decision_client=FakeDecisionClient()))
    assert r3.kind == "partial"
    assert "Turned on the Office Lamp" in r3.spoken
    assert "Hall Light didn't change" in r3.spoken
    assert isinstance(home.dispatch({"request": "turn on the Office Lamp"}), Changed)


def test_builtin_routes_loads_lights_model_and_exact_modes() -> None:
    from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes

    assert "lights" in BUILTIN_ROUTE_NAMES
    default_routes = load_builtin_routes(("lights",))
    assert [r.name for r in default_routes] == ["lights"]
    assert default_routes[0].form is not None
    exact_routes = load_builtin_routes(("lights",), target_picker="exact")
    assert [r.name for r in exact_routes] == ["lights"]
    with pytest.raises(ValueError, match="target_picker"):
        load_builtin_routes(("lights",), target_picker="guess")


def test_skill_choice_validation_and_safe_wrappers() -> None:
    from onmysayso_tools.skill_spec import (
        ChoiceRequest,
        Skill,
        SkillChoice,
        SkillResult,
        SkillStatus,
        safe_prepare_choice,
        safe_resolve_choice,
    )

    with pytest.raises(ValueError, match="must not contain 'none'"):
        ChoiceRequest(options={"none": "Nope"}, instructions="Pick one.")
    with pytest.raises(ValueError, match="non-empty strings"):
        ChoiceRequest(options={}, instructions="Pick one.")
    with pytest.raises(ValueError, match="non-empty strings"):
        ChoiceRequest(options={"": "Blank"}, instructions="Pick one.")
    with pytest.raises(ValueError, match="non-empty string"):
        ChoiceRequest(options={"a": "A"}, instructions="   ")
    with pytest.raises(ValueError, match="callable"):
        SkillChoice(prepare="nope", resolve=lambda _t, _o, _p: None)  # type: ignore[arg-type]

    crashing = Skill(
        name="crashy",
        description="Crashes inside choice callbacks.",
        examples=("test",),
        read_args=lambda _t: None,
        choice=SkillChoice(
            prepare=lambda _t, _o: (_ for _ in ()).throw(RuntimeError("boom")),
            resolve=lambda _t, _o, _p: (_ for _ in ()).throw(RuntimeError("boom")),
        ),
        run=lambda _a, _c: SkillResult(SkillStatus.OK),
        speak=lambda _r: "ok",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    assert safe_prepare_choice(crashing, "x", offered=(("Office Lamp", "light"),)) is None
    assert safe_resolve_choice(crashing, "x", offered=(("Office Lamp", "light"),), picked="a") is None


def test_screening_covers_all_removed_light_routes_safety_cases() -> None:
    from onmysayso_tools.light_state import safe_lights_for_turn

    def _screen(pairs: tuple[tuple[str, str], ...]) -> set[str]:
        devs = tuple(Device(n, d, f"{d}.{i}") for i, (n, d) in enumerate(pairs))
        return set(safe_lights_for_turn(devs, pairs).safe_options)

    # Duplicates (case-insensitive and singular/plural) excluded.
    assert _screen((("Den Spots", "light"), ("den spots", "light"))) == set()
    assert _screen((("Kitchen Light", "light"), ("Kitchen Lights", "light"))) == set()
    assert _screen((("Ceiling Light", "light"), ("Ceiling Light", "light"), ("Office Lamp", "light"))) == {"Office Lamp"}
    # Light named "none" excluded.
    assert _screen((("None", "light"), ("Office Lamp", "light"))) == {"Office Lamp"}
    # Collisions with non-lights (exact and after appending "light") excluded.
    assert _screen((("Office Light", "light"), ("Office Light", "switch"), ("Kitchen Lights", "light"))) == {"Kitchen Lights"}
    assert _screen((("Den", "light"), ("Den Light", "switch"))) == set()
    assert _screen((("Porch", "light"), ("Porch Light Socket", "switch"))) == set()
    # Appending "light" colliding with another light excluded.
    assert _screen((("Kitchen", "light"), ("Kitchen Light", "light"))) == {"Kitchen Light"}
    # Possessive and plural restricted words excluded.
    assert _screen((
        ("Garage's Light", "light"),
        ("Camera's Light", "light"),
        ("Alarm's Light", "light"),
        ("Gates Light", "light"),
        ("Alarms Light", "light"),
        ("Locks Light", "light"),
        ("Office Lamp", "light"),
    )) == {"Office Lamp"}

    # Curly apostrophe possessive light name matches.
    mom_home = FakeHome(
        devices=(Device("Mom's Lamp", "light", "light.mom"),),
        device_rooms={"light.mom": "bedroom"},
    )
    skill = LightSkill()
    resp = skill.handle("turn off mom\u2019s lamp", _env(mom_home))
    assert resp.kind == "done"
    assert resp.requests_sent == ("turn off the Mom's Lamp",)

    # Room-named light always keeps the word "light".
    den_home = FakeHome(
        devices=(Device("Den", "light", "light.den"),),
        device_rooms={"light.den": "den"},
    )
    resp_den = skill.handle("turn off the den", _env(den_home))
    assert resp_den.kind == "done"
    assert resp_den.requests_sent == ("turn off the Den light",)

    # Multi-word grounding check prevents picking unrelated light.
    home = FakeHome()
    client = _RecordingDecision({"action": "off"}, pick_lights=("Bedroom Floor Lamp",))
    resp_g = skill.handle("turn off the bedroom desk lamp extra", _env(home, decision_client=client))
    assert resp_g.kind == "handon" and resp_g.handon_reason == "ungrounded_pick"
    assert home.requests == []

    # send_targets=False (target_picker="exact") never sends target options to decision model.
    exact_skill = LightSkill(send_targets=False)
    rec = _RecordingDecision({"action": "off"}, pick_lights=("Office Lamp",))
    resp_ex = exact_skill.handle("lights please", _env(home, decision_client=rec))
    assert resp_ex.kind == "ask"
    assert all(not any(k.startswith("target") for k in call) for call in rec.calls)

    # Dropped get/out, non-light noun, and cross-direction refusals.
    for bad in (
        "get the office lamp off",
        "put out the kitchen lights",
        "turn off the front door",
        "turn off the garage door",
        "turn off the garage's light",
        "turn off the hall fan",
        "turn on the kitchen lights off",
        "turn off the kitchen lights on",
    ):
        assert parse_light_turn(bad, has_history=False) is not None
        r_bad = skill.handle(bad, _env(home))
        assert r_bad.requests_sent == (), bad


def test_compound_all_light_and_mixed_sentences() -> None:
    home = FakeHome()
    skill = LightSkill()
    # Multi-clause sentences are outside code shapes (hand on without model), and run via the decision model.
    assert skill.handle("kitchen lights off and also the office lamp to 30%", _env(home)).kind == "handon"
    r_ok = skill.handle("kitchen lights off and also the office lamp to 30%", _env(home, decision_client=FakeDecisionClient()))
    assert r_ok.kind == "done"
    assert r_ok.requests_sent == (
        "turn off the Kitchen Ceiling Light",
        "turn off the Kitchen Strip light",
        "set the Office Lamp brightness to 30 percent",
    )
    assert skill.handle("turn off the office lamp. And the hall light too", _env(home)).kind == "handon"
    r_ms = skill.handle("turn off the office lamp. And the hall light too", _env(home, decision_client=FakeDecisionClient()))
    assert r_ms.kind == "done"
    assert r_ms.requests_sent == ("turn off the Office Lamp", "turn off the Hall Light")

    # Mixed light + non-light hands on whole (with and without model).
    assert isinstance(parse_light_turn("turn off the office lamp. And cook dinner"), HandOn)
    assert skill.handle("turn off the office lamp. And cook dinner", _env(home, decision_client=FakeDecisionClient())).kind == "handon"


def test_massive_jsonl_scorer_with_five_made_up_lines(tmp_path: Any) -> None:
    import json

    from evals.lights.run import run_massive_eval

    rows = [
        {
            "id": "m1", "locale": "en-US", "partition": "test", "scenario": "iot",
            "intent": "iot_hue_lightoff",
            "utt": "turn off the kitchen lights",
            "annot_utt": "turn off the [house_place : kitchen] [device_type : lights]",
        },
        {
            "id": "m2", "locale": "en-US", "partition": "test", "scenario": "iot",
            "intent": "iot_hue_lightchange",
            "utt": "set the office lamp to 40 percent",
            "annot_utt": "set the [house_place : office] [device_type : lamp] to [change_amount : 40 percent]",
        },
        {
            "id": "m3", "locale": "en-US", "partition": "test", "scenario": "iot",
            "intent": "iot_hue_lightchange",
            "utt": "make the dining chandelier blue",
            "annot_utt": "make the [house_place : dining] [device_type : chandelier] [color_type : red]",
        },
        {
            "id": "m4", "locale": "en-US", "partition": "test", "scenario": "iot",
            "intent": "iot_hue_lightdim",
            "utt": "dim the porch light in five minutes",
            "annot_utt": "dim the [house_place : porch] [device_type : light] in five minutes",
        },
        {
            "id": "m5", "locale": "en-US", "partition": "test", "scenario": "iot",
            "intent": "iot_hue_lightup",
            "utt": "brighten the den spots",
            "annot_utt": "brighten the [house_place : den] [device_type : spots] to [change_amount : 70 percent]",
        },
    ]
    sample = tmp_path / "massive_sample.jsonl"
    sample.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = run_massive_eval(sample)
    assert summary.total == 5
    assert summary.right == 2
    assert summary.wrong_field == 1
    assert summary.missed_field == 1
    assert summary.handed_on == 1
    assert summary.by_field["colour"].wrong_field == 1
    assert summary.by_field["amount"].missed_field == 1
    assert summary.by_field["place"].handed_on == 1


def test_grounding_near_names_and_similar_restricted_devices() -> None:
    from onmysayso_tools.light_state import ground_picked_targets, safe_lights_for_turn

    # Near names: Office Lamp / Office Lights, Bedroom Floor Lamp, Hall Light / Hallway,
    # plus restricted/non-light devices with similar names.
    devs = (
        Device("Office Lamp", "light", "light.office_lamp", can=("brightness",)),
        Device("Office Lights", "light", "light.office_lights", can=("brightness",)),
        Device("Bedroom Desk Lamp", "light", "light.bedroom_desk", can=("brightness",)),
        Device("Bedroom Floor Lamp", "light", "light.bedroom_floor", can=("brightness",)),
        Device("Hall Light", "light", "light.hall", can=()),
        Device("Hallway", "light", "light.hallway", can=()),
        Device("Office Door", "lock", "lock.office_door"),
        Device("Office Door Light", "light", "light.office_door"),
        Device("Office Camera", "camera", "camera.office"),
        Device("Office Back Light", "light", "light.office_back_1"),
        Device("office back light", "light", "light.office_back_2"),
        Device("Hall Fan", "fan", "fan.hall"),
    )
    rooms = {
        "light.office_lamp": "office",
        "light.office_lights": "office",
        "light.bedroom_desk": "bedroom",
        "light.bedroom_floor": "bedroom",
        "light.hall": "hall",
        "light.hallway": "hallway",
        "light.office_door": "office",
        "light.office_back_1": "office",
        "light.office_back_2": "office",
    }
    screening = tuple(
        (d.name, "__blocked__" if d.domain in ("lock", "camera") else d.domain) for d in devs
    )
    offered = tuple(d for d in devs if d.domain not in ("lock", "camera"))
    screened = safe_lights_for_turn(offered, screening, device_rooms=rooms)
    assert "Office Door Light" not in screened.by_clean
    assert "Office Back Light" not in screened.by_clean

    # Extra filler words allowed when distinguishing name word was said.
    assert ground_picked_targets("please kindly switch off the office lamp for me", ("Office Lamp",), screened, rooms) == ("ok", ("Office Lamp",))
    assert ground_picked_targets("please kindly switch off the office lights for me", ("Office Lights",), screened, rooms) == ("ok", ("Office Lights",))
    assert ground_picked_targets("turn off the bedroom floor amp please", ("Bedroom Floor Lamp",), screened, rooms) == ("ok", ("Bedroom Floor Lamp",))
    assert ground_picked_targets("could you pop the hall light off", ("Hall Light",), screened, rooms) == ("ok", ("Hall Light",))
    assert ground_picked_targets("turn on the hallway right now", ("Hallway",), screened, rooms) == ("ok", ("Hallway",))

    # Wrong near-name pick is refused.
    assert ground_picked_targets("switch off the office lights for me", ("Office Lamp",), screened, rooms) == ("ungrounded", ())
    assert ground_picked_targets("turn off the bedroom desk lamp", ("Bedroom Floor Lamp",), screened, rooms) == ("ungrounded", ())
    assert ground_picked_targets("turn off the hallway", ("Hall Light",), screened, rooms) == ("ungrounded", ())

    # Tied / ambiguous near names refuse single pick and return the tied candidates.
    g_status, g_cands = ground_picked_targets("turn off the office please", ("Office Lamp",), screened, rooms)
    assert g_status == "ambiguous"
    assert set(g_cands) == {"Office Lamp", "Office Lights"}

    g_bed, bed_cands = ground_picked_targets("make the bedroom light on", ("Bedroom Floor Lamp",), screened, rooms)
    assert g_bed == "ambiguous"
    assert set(bed_cands) == {"Bedroom Desk Lamp", "Bedroom Floor Lamp"}

    # Restricted / duplicate / non-light devices of similar name are refused even if model picks a safe light.
    assert ground_picked_targets("turn off the office door", ("Office Lamp",), screened, rooms) == ("blocked", ())
    assert ground_picked_targets("turn off the office door light", ("Office Lamp",), screened, rooms) == ("blocked", ())
    assert ground_picked_targets("turn off the office camera", ("Office Lamp",), screened, rooms) == ("blocked", ())
    assert ground_picked_targets("turn off the office back light", ("Office Lamp",), screened, rooms) == ("blocked", ())
    assert ground_picked_targets("turn off the hall fan", ("Hall Light",), screened, rooms) == ("blocked", ())
    # No telling word at all is refused.
    assert ground_picked_targets("turn on the blorf thing", ("Office Lamp",), screened, rooms) == ("ungrounded", ())

    # Safe light vs blocked switch collision ("Office Light" switch + safe "Office Lamp").
    col_devs = (
        Device("Office Lamp", "light", "light.office_lamp"),
        Device("Office Light", "switch", "switch.office_light"),
    )
    col_scr = safe_lights_for_turn(col_devs, tuple((d.name, d.domain) for d in col_devs), device_rooms={"light.office_lamp": "office"})
    assert ground_picked_targets("turn off the office lamp", ("Office Lamp",), col_scr, {"light.office_lamp": "office"}) == ("ok", ("Office Lamp",))
    assert ground_picked_targets("turn off the office light", ("Office Lamp",), col_scr, {"light.office_lamp": "office"}) == ("blocked", ())


def test_open_fields_sent_in_one_request_over_whole_sentence() -> None:
    # Room dark/bright complaints go to the decision model with ALL questions in ONE request.
    home = FakeHome()
    rec = _RecordingDecision({"action": "on"}, pick_lights=("Kitchen Ceiling Light", "Kitchen Strip"))
    skill = LightSkill()
    resp = skill.handle("it's too dark in the kitchen", _env(home, decision_client=rec))
    assert resp.kind == "done"
    assert resp.requests_sent == ("turn on the Kitchen Ceiling Light", "turn on the Kitchen Strip light")
    assert len(rec.calls) == 1
    assert {"change_now", "only_lights", "amount", "colour_choice"} <= set(rec.calls[0])

    # Non-command mentioning a room hands on instead of asking when decision model returns talk.
    home_nc = FakeHome()
    rec_nc = _RecordingDecision({"action": None}, change_now="talk")
    resp_nc = skill.handle("the kitchen smells wonderful", _env(home_nc, decision_client=rec_nc))
    assert resp_nc.kind == "handon"
    assert resp_nc.handon_reason == "not_a_request"
    assert len(rec_nc.calls) == 1
    assert home_nc.requests == []

    # Descriptive intensity word sends all questions in ONE request over whole sentence.
    home_sb = FakeHome()
    rec_sb = _RecordingDecision({"action": "brightness", "amount": "100"}, pick_lights=("Dining Chandelier",))
    resp_sb = skill.handle("put the dining chandelier on super bright", _env(home_sb, decision_client=rec_sb))
    assert resp_sb.kind == "done"
    assert resp_sb.requests_sent == ("set the Dining Chandelier brightness to 100 percent",)
    assert len(rec_sb.calls) == 1
    assert {"change_now", "only_lights", "amount", "colour_choice"} <= set(rec_sb.calls[0])

    # Unsupported colour word ("rainbow") goes to decision model and reports unsupported cleanly.
    home_rb = FakeHome()
    rec_rb = _RecordingDecision({"action": "colour"}, pick_lights=("Hall Light",))
    resp_rb = skill.handle("make the hall light rainbow", _env(home_rb, decision_client=rec_rb))
    assert resp_rb.kind == "unsupported"
    assert "doesn't support colour" in resp_rb.spoken


def test_politeness_vs_real_guards_and_inline_corrections() -> None:
    home = FakeHome()
    skill = LightSkill()

    # Long polite framing + "shut off" is outside code shapes (hands on without model), succeeds via decision model.
    long_polite = "if it isn't too much trouble please shut off the porch light thank you so much"
    assert skill.handle(long_polite, _env(home)).kind == "handon"
    r_pol = skill.handle(long_polite, _env(home, decision_client=FakeDecisionClient()))
    assert r_pol.kind == "done"
    assert r_pol.requests_sent == ("turn off the Porch Light",)

    # Real restrictions/conditions/times/negations still hand over (both without and with decision model)!
    fake = FakeDecisionClient()
    for bad, reason in (
        ("shut the door", "restricted"),
        ("shut off the front door light", "restricted"),
        ("turn off the kitchen ceiling light no wait the front door", "restricted"),
    ):
        for cl in (None, fake):
            r_bad = skill.handle(bad, _env(home, decision_client=cl))
            assert r_bad.kind == "handon" and r_bad.handon_reason == reason, f"{bad!r} -> {r_bad}"
    for bad, model_reason in (
        ("turn on the den spots no don't turn them on", "not_a_request"),
        ("turn off the hall light and wait 5 minutes", "timed_or_conditional"),
        ("turn off the hall light and wait until sunset", "timed_or_conditional"),
        ("turn on the office lamp if it gets dark", "timed_or_conditional"),
    ):
        assert skill.handle(bad, _env(home)).kind == "handon", bad
        r_bad = skill.handle(bad, _env(home, decision_client=fake))
        assert r_bad.kind == "handon" and r_bad.handon_reason == model_reason, f"{bad!r} -> {r_bad}"

    # Inline correction uses decision model (code does not guess on "no"); ambiguous correction asks!
    assert skill.handle("turn off the kitchen, no, the den spots", _env(home)).kind == "handon"
    r_corr = skill.handle("turn off the kitchen, no, the den spots", _env(home, decision_client=fake))
    assert r_corr.kind == "done"
    assert r_corr.requests_sent == ("turn off the Den Spots",)

    r_amb_corr = skill.handle("turn off the office lamp no wait the bedroom light", _env(home, decision_client=fake))
    assert r_amb_corr.kind == "ask"
    assert set(r_amb_corr.asked_candidates) == {"Bedroom Desk Lamp", "Bedroom Floor Lamp"}

    # STT misheard word: accepted with telling word, refused when no telling word was said.
    r_stt_ok = skill.handle("turn off the bedroom floor amp", _env(home, decision_client=fake))
    assert r_stt_ok.kind == "done"
    assert r_stt_ok.requests_sent == ("turn off the Bedroom Floor Lamp",)

    # Real decision client picking a light when no telling word was said is still refused.
    r_stt_none = skill.handle(
        "turn on the blorf",
        _env(home, decision_client=_RecordingDecision({"action": "on"}, pick_lights=("Office Lamp",))),
    )
    assert r_stt_none.kind == "handon"
    assert r_stt_none.handon_reason == "ungrounded_pick"


class _EagerDecision:
    """Wrong-on-purpose client: always says change now, only lights, and picks off for the first light."""

    def choose_many(self, questions: Mapping[str, ChoiceQuestion], _state: Mapping[str, Any]) -> Mapping[str, str | None]:
        out: dict[str, str | None] = {}
        first_target = next((k for k in questions if k.startswith("target_")), None)
        for n in questions:
            if n == "change_now":
                out[n] = "now"
            elif n == "only_lights":
                out[n] = "only_lights"
            elif n == "action" or n == first_target:
                out[n] = "off"
            elif n.startswith("target_"):
                out[n] = "not_meant"
            else:
                out[n] = None
        return out


@pytest.mark.parametrize("client", [None, FakeDecisionClient(), _EagerDecision()])
@pytest.mark.parametrize("said", [
    "the office lamp is on", "all the lights are off", "the lights in here are off", "the office likes 10%",
    "I turned off the hall light already", "Sorry, I did turn off the hall light", "she told me to dim the hall light",
    "dim lights are nice for dinner", "the kitchen lights turn off by themselves", "leave the hall light on",
    "turn off the hall light. The office lamp is on.", "turn off all the lights except the hall light",
])
def test_a_report_about_lights_switches_nothing_and_is_handed_on(client: Any, said: str) -> None:
    if isinstance(client, FakeDecisionClient) and said == "turn off all the lights except the hall light":
        return
    home = FakeHome()
    resp = LightSkill().handle(said, _env(home, room="office", decision_client=client))
    assert home.requests == [], resp
    if not isinstance(client, _EagerDecision) or said != "the kitchen lights turn off by themselves":
        assert resp.kind == "handon", resp


@pytest.mark.parametrize("said", [
    "I like the office lights", "nice lights", "the lights in here are lovely", "lose the lights", "turn it off", "cut the grass",
    "make the office lamp look like a pirate ship", "the bedroom lamp fell over",
])
def test_no_question_back_when_no_change_of_a_light_was_clearly_asked_for(said: str) -> None:
    home = FakeHome()
    for client in (None, FakeDecisionClient()):
        assert LightSkill().handle(said, _env(home, room="office", decision_client=client)).kind == "handon"
    assert home.requests == []


def test_a_clear_change_with_an_open_light_is_asked_about() -> None:
    home = FakeHome()
    assert LightSkill().handle("turn off the lights", _env(home)).kind == "ask"
    assert LightSkill().handle("dim the bedroom lamp", _env(home)).asked_candidates == ("Bedroom Desk Lamp", "Bedroom Floor Lamp")
    # In a home with one light there is nothing to ask.
    one = FakeHome(devices=tuple(d for d in FakeHome().devices if d.name == "Office Lamp"))
    assert LightSkill().handle("turn off the lights", _env(one)).requests_sent == ("turn off the Office Lamp",)


def test_what_should_i_do_is_answered_with_a_word() -> None:
    from onmysayso_tools.form import OpenForm

    # "change the office lamp" is outside code shapes -> hands on without a model.
    assert LightSkill().handle("change the office lamp", _env(FakeHome())).kind == "handon"
    # Answering an open action/value question works strictly by whole-sentence shape.
    for answer, request in (("off", "turn off the Office Lamp"), ("make it blue", "set the Office Lamp to blue"),
                            ("40 percent", "set the Office Lamp brightness to 40 percent")):
        home, skill = FakeHome(), LightSkill()
        env = _env(home)
        skill.form_store.put(env.key, OpenForm(form_name=LIGHT_FORM.name, values={"targets": ["Office Lamp"]}, asked_field="action"))
        assert skill.handle(answer, env).requests_sent == (request,)


@pytest.mark.parametrize("client", [None, FakeDecisionClient()])
def test_a_place_that_fits_no_light_never_switches_another(client: Any) -> None:
    home = FakeHome()
    for said in ("turn off the upstairs hall one", "turn off the upstairs hall light", "turn on the tall one in the office"):
        assert LightSkill().handle(said, _env(home, decision_client=client)).kind == "handon", said
    asked = LightSkill().handle("turn off the upstairs bedroom lamp", _env(home, decision_client=client))
    if client is None:
        assert asked.kind == "handon" and home.requests == []
    else:
        assert asked.asked_candidates == ("Bedroom Desk Lamp", "Bedroom Floor Lamp") and home.requests == []
    # The place is in the name of a light on offer: then it does fit.
    up = FakeHome(devices=(Device("Upstairs Hall", "light", "light.up"), Device("Hall Light", "light", "light.hall")))
    assert LightSkill().handle("turn off the upstairs hall light", _env(up, decision_client=client)).requests_sent == (
        "turn off the Upstairs Hall light",)


@pytest.mark.parametrize("said", [
    "turn on the office lamp to blorple", "turn on the office lamp in puce", "turn on the office lamp at 150 percent", "turn on the office lamp 150 percent",
    "turn on the den spots to a soft glow in the den",
])
def test_a_colour_or_amount_that_was_not_understood_is_said(said: str) -> None:
    resp = LightSkill().handle(said, _env(FakeHome(), decision_client=FakeDecisionClient()))
    assert resp.kind == "partial" and resp.spoken.startswith("Turned on the ") and resp.spoken.endswith(MISSED_VALUE)


def test_a_colour_that_goes_with_an_amount_is_not_dropped_in_silence() -> None:
    resp = LightSkill().handle("set the office lamp to 40 percent blue", _env(FakeHome(), decision_client=FakeDecisionClient()))
    assert resp.spoken == f"Set the Office Lamp to 40 percent. {MISSED_VALUE}"


def test_an_unknown_colour_is_asked_for_and_not_taken_for_white() -> None:
    home, skill = FakeHome(), LightSkill()
    resp = skill.handle(
        "make the office lamp rainbow coloured",
        _env(home, decision_client=_RecordingDecision({"action": "colour"}, pick_lights=("Office Lamp",))),
    )
    assert (resp.kind, resp.spoken, home.requests) == ("ask", "Which colour for the Office Lamp?", [])
    assert skill.handle("blue", _env(home)).requests_sent == ("set the Office Lamp to blue",)


def test_words_that_describe_the_light_are_no_missed_value() -> None:
    for said in ("turn on the blinding porch light", "turn on the bright porch light", "turn on the floor lamp in the bedroom"):
        assert LightSkill().handle(said, _env(FakeHome(), decision_client=FakeDecisionClient())).kind == "done", said
    # "Blue" says which light here; it used to turn the light blue instead of off.
    home = FakeHome()
    LightSkill().handle("turn off the blue office lamp", _env(home, decision_client=FakeDecisionClient()))
    assert home.requests == ["turn off the Office Lamp"]


def test_it_is_the_light_only_while_the_host_says_so() -> None:
    home, skill = FakeHome(), LightSkill()
    lamp = _env(home)
    skill.handle("turn on the hall light", lamp)
    for said in ("turn it off", "undo that", "back off"):  # something else was done in between
        assert skill.handle(said, replace(lamp, just_about=())).kind == "handon"
    assert skill.handle("turn it off", replace(lamp, just_about=("light.hall",))).requests_sent == ("turn off the Hall Light",)
    # The chat model was the last to speak about it: this skill has no history of it.
    assert LightSkill().handle("turn it off", replace(lamp, just_about=("light.porch",))).requests_sent == ("turn off the Porch Light",)


def test_it_is_not_the_only_light_of_the_home_by_default() -> None:
    one = FakeHome(devices=tuple(d for d in FakeHome().devices if d.name == "Office Lamp"))
    assert LightSkill().handle("turn it off", _env(one)).kind == "handon" and one.requests == []


def test_a_colour_the_model_makes_out_is_set_and_not_only_switched_on() -> None:
    picks = _RecordingDecision({"action": "on", "colour_choice": "blue"}, pick_lights=("Office Lamp",))
    resp = LightSkill().handle("turn on the office lamp like a blueberry", _env(FakeHome(), decision_client=picks))
    assert resp.requests_sent == ("set the Office Lamp to blue",) and resp.kind == "done"


@pytest.mark.parametrize("said,sent,by_code", [
    ("let's turn off the hall light", "turn off the Hall Light", False),
    ("I want the hall light off", "turn off the Hall Light", False),
    ("I'd like you to turn on the hall light", "turn on the Hall Light", False),
    ("turn on the office lamp at 40 percent", "set the Office Lamp brightness to 40 percent", True),
])
def test_ordinary_ways_to_ask_need_no_model(said: str, sent: str, by_code: bool) -> None:
    if by_code:
        assert LightSkill().handle(said, _env(FakeHome())).requests_sent == (sent,)
    else:
        assert LightSkill().handle(said, _env(FakeHome())).kind == "handon"
        assert LightSkill().handle(said, _env(FakeHome(), decision_client=FakeDecisionClient())).requests_sent == (sent,)


def test_a_command_someone_is_quoted_with_is_for_the_model_to_judge() -> None:
    home = FakeHome()
    for said in ("mommy said put the den spots off", "turn off the hall light. mommy said put the den spots off"):
        assert LightSkill().handle(said, _env(home)).kind == "handon" and home.requests == [], said
    resp = LightSkill().handle("mommy said put the den spots off", _env(home, decision_client=FakeDecisionClient()))
    assert resp.requests_sent == ("turn off the Den Spots",)


def test_a_wish_the_model_reads_whole_has_no_missed_value() -> None:
    for said in ("it's way too dark in here", "please give us some brightness in here"):
        assert LightSkill().handle(said, _env(FakeHome(), room="hall", decision_client=FakeDecisionClient())).spoken == "Turned on the Hall Light."


class _AllOffDecision:
    """Wrong-on-purpose client: always says change now, only lights, and 'off' for every light."""

    def choose_many(self, questions: Mapping[str, ChoiceQuestion], _state: Mapping[str, Any]) -> Mapping[str, str | None]:
        return {
            k: ("now" if k == "change_now" else "only_lights" if k == "only_lights" else "off" if k.startswith("target_") else None)
            for k in questions
        }


def test_round3_p1_any_two_actions_values_or_colours_never_merged() -> None:
    home = FakeHome()
    skill = LightSkill()
    for said in (
        "make the office lamp brighter and the den spots dimmer",
        "den spots warmer and office lamp cooler",
        "office lamp brighter, den spots off",
        "office lamp to 30 percent and den spots brighter",
    ):
        home.requests.clear()
        resp = skill.handle(said, _env(home))
        assert resp.kind == "handon", (said, resp)
        assert home.requests == [], (said, home.requests)

    # Every ordered pair of the 8 actions with 'and' and ',', with and without verbs.
    verb_forms = {
        "on": "turn on the {t}",
        "off": "turn off the {t}",
        "brightness": "set the {t} to 30 percent",
        "brighter": "brighten the {t}",
        "dimmer": "dim the {t}",
        "warmer": "make the {t} warmer",
        "cooler": "make the {t} cooler",
        "colour": "make the {t} blue",
    }
    bare_forms = {
        "on": "{t} on",
        "off": "{t} off",
        "brightness": "{t} to 30 percent",
        "brighter": "{t} brighter",
        "dimmer": "{t} dimmer",
        "warmer": "{t} warmer",
        "cooler": "{t} cooler",
        "colour": "{t} blue",
    }
    exp_office = {
        "on": "turn on the Office Lamp",
        "off": "turn off the Office Lamp",
        "brightness": "set the Office Lamp brightness to 30 percent",
        "brighter": "set the Office Lamp brightness to 70 percent",
        "dimmer": "set the Office Lamp brightness to 30 percent",
        "warmer": "set the Office Lamp color temperature to 3000 kelvin",
        "cooler": "set the Office Lamp color temperature to 4000 kelvin",
        "colour": "set the Office Lamp to blue",
    }
    exp_kitchen = {
        "on": "turn on the Kitchen Strip light",
        "off": "turn off the Kitchen Strip light",
        "brightness": "set the Kitchen Strip light brightness to 30 percent",
        "brighter": "set the Kitchen Strip light brightness to 60 percent",
        "dimmer": "set the Kitchen Strip light brightness to 20 percent",
        "warmer": "set the Kitchen Strip light color temperature to 2500 kelvin",
        "cooler": "set the Kitchen Strip light color temperature to 3500 kelvin",
        "colour": "set the Kitchen Strip light to blue",
    }
    action_names = tuple(verb_forms)
    for a in action_names:
        for b in action_names:
            if a == b:
                continue
            for sep in (" and ", ", "):
                for first_fmt, second_fmt in (
                    (bare_forms[a], bare_forms[b]),
                    (verb_forms[a], bare_forms[b]),
                    (verb_forms[a], verb_forms[b]),
                    (bare_forms[a], verb_forms[b]),
                ):
                    sent = first_fmt.format(t="office lamp") + sep + second_fmt.format(t="kitchen strip")
                    pair_home = FakeHome()
                    resp = skill.handle(sent, _env(pair_home))
                    # Must either hand on OR match the single-verb joined-target shape ("dim/brighten A and B to 30 percent").
                    if resp.kind == "handon":
                        assert pair_home.requests == [], (sent, pair_home.requests)
                    else:
                        assert a in ("dimmer", "brighter") and b == "brightness" and first_fmt is verb_forms[a] and second_fmt is bare_forms[b], (
                            sent, resp, pair_home.requests,
                        )
                        assert pair_home.requests == [exp_office["brightness"], exp_kitchen["brightness"]], (sent, pair_home.requests)

    # Two values or two colours in one clause (including word values and mixed to/percent forms).
    for said in (
        "office lamp to 30 percent and den spots to 50 percent",
        "office lamp to 30 percent, den spots to 50 percent",
        "office lamp to half and den spots to 30 percent",
        "office lamp to half, den spots to full",
        "office lamp to 30 and den spots 50 percent",
        "office lamp blue and den spots red",
        "office lamp blue, den spots red",
    ):
        home.requests.clear()
        resp = skill.handle(said, _env(home))
        assert resp.kind == "handon", (said, resp)
        assert home.requests == [], (said, home.requests)


def test_round3_p2_unknown_place_never_switches_whole_house() -> None:
    home = FakeHome()
    skill = LightSkill()
    for said in (
        "turn off all the lights downstairs",
        "turn off all the lights outside",
        "turn off all the lights upstairs",
        "turn off all the lights in the garage",
        "turn off all the lights in the conservatory",
        "turn off all the lights on the balcony",
    ):
        home.requests.clear()
        resp = skill.handle(said, _env(home, decision_client=_AllOffDecision()))
        assert resp.kind in ("handon", "ask"), (said, resp)
        assert home.requests == [], (said, home.requests)

    # Even in a home where 'garage' is not a lock/restricted word, unknown place 'in the garage' never turns off all lights.
    no_lock_home = FakeHome(
        devices=tuple(d for d in FakeHome().devices if d.domain == "light" and d.name not in ("Patio Light", "Attic Bulb", "attic bulb", "Front Door Light", "Alarm Status Light")),
    )
    resp_garage = skill.handle("turn off all the lights in the garage", _env(no_lock_home, decision_client=_AllOffDecision()))
    assert resp_garage.kind in ("handon", "ask"), resp_garage
    assert no_lock_home.requests == []

    # When a room/device actually HAS that place name, it is allowed.
    down_home = FakeHome(
        devices=(
            Device("Kitchen Light", "light", "light.k"),
            Device("Hall Light", "light", "light.h"),
        ),
        device_rooms={"light.k": "downstairs", "light.h": "downstairs"},
    )
    resp_ok = skill.handle("turn off all the lights downstairs", _env(down_home, decision_client=_AllOffDecision()))
    assert resp_ok.kind == "done" and len(resp_ok.requests_sent) == 2

    # Answer for some lights is still fine when no unknown-place whole-house claim applies.
    home.requests.clear()
    one_off = _RecordingDecision({"action": "off"}, pick_lights=("Office Lamp",))
    resp_some = skill.handle("turn off the office lamp, we are leaving", _env(home, decision_client=one_off))
    assert resp_some.kind == "done" and resp_some.requests_sent == ("turn off the Office Lamp",)


def test_round3_p2_no_confident_answer_for_named_light_never_dropped() -> None:
    class _PartialMapDecision:
        def __init__(self, mapping: Mapping[str, str | None], *, omit: str | None = None) -> None:
            self._mapping = dict(mapping)
            self._omit = omit

        def choose_many(self, questions: Mapping[str, ChoiceQuestion], _state: Mapping[str, Any]) -> Mapping[str, str | None]:
            out: dict[str, str | None] = {}
            for k, q in questions.items():
                if k == "change_now":
                    out[k] = "now"
                elif k == "only_lights":
                    out[k] = "only_lights"
                elif k.startswith("target_"):
                    matched_name = next((n for n in self._mapping if f"'{n}'" in q.instructions), None)
                    if matched_name is not None and matched_name == self._omit:
                        continue
                    out[k] = self._mapping[matched_name] if matched_name is not None else "not_meant"
                else:
                    out[k] = None
            return out

    home = FakeHome()
    skill = LightSkill()
    utterance = "turn off the hall light, the office lamp and the den spots, we are leaving"

    for label, client in (
        ("none_value", _PartialMapDecision({"Hall Light": "off", "Office Lamp": "off", "Den Spots": None})),
        ("literal_none", _PartialMapDecision({"Hall Light": "off", "Office Lamp": "off", "Den Spots": "none"})),
        ("omitted_key", _PartialMapDecision({"Hall Light": "off", "Office Lamp": "off", "Den Spots": "off"}, omit="Den Spots")),
    ):
        home.requests.clear()
        resp = skill.handle(utterance, _env(home, decision_client=client))
        if resp.kind == "handon":
            assert home.requests == [], (label, home.requests)
        else:
            assert "Den Spots" in resp.spoken, (label, resp)

    # An unmentioned light with None must NOT block the named lights.
    home.requests.clear()
    unnamed_none = _PartialMapDecision({"Hall Light": "off", "Office Lamp": "off", "Den Spots": "off", "Kitchen Strip": None})
    resp_ok = skill.handle(utterance, _env(home, decision_client=unnamed_none))
    assert resp_ok.kind == "done"
    assert set(resp_ok.requests_sent) == {"turn off the Hall Light", "turn off the Office Lamp", "turn off the Den Spots"}

    # Fails if 'unclear' is ever treated as 'not_meant': Den Spots='unclear' must hand on, never drop silently.
    home.requests.clear()
    unclear_client = _PartialMapDecision({"Hall Light": "off", "Office Lamp": "off", "Den Spots": "unclear"})
    resp_unclear = skill.handle(utterance, _env(home, decision_client=unclear_client))
    assert resp_unclear.kind == "handon"
    assert resp_unclear.handon_reason == "unknown_action"
    assert home.requests == []


def test_round3_p3_all_in_house_both_of_them_and_fragment() -> None:
    from onmysayso_tools.light_state import _WHOLE_HOUSE_RE

    # 1. 'turn off all the lights in the house' works by code AND _WHOLE_HOUSE_RE lookahead does not backtrack.
    assert _WHOLE_HOUSE_RE.search("turn off all the lights in the house")
    assert _WHOLE_HOUSE_RE.search("turn off all the lights in my home")
    assert not _WHOLE_HOUSE_RE.search("turn off all the lights in the garage")
    assert not _WHOLE_HOUSE_RE.search("turn off all the lights on the balcony")

    home = FakeHome()
    skill = LightSkill()
    for said in (
        "turn off all the lights in the house",
        "turn off all the lights in my house",
        "turn off all the lights in the home",
    ):
        home.requests.clear()
        resp = skill.handle(said, _env(home))
        assert resp.kind == "done", (said, resp)
        assert len(resp.requests_sent) == 9, (said, resp.requests_sent)

    # 2. 'both of them' after 'Which light did you mean?' (9 candidates) never switches all 9.
    home.requests.clear()
    q = skill.handle("turn off the light", _env(home))
    assert q.kind == "ask" and q.spoken == "Which light did you mean?"
    a = skill.handle("both of them", _env(home))
    assert home.requests == [], a
    assert a.kind == "handon"

    # 'both of them' after 2 offered candidates still switches those 2.
    assert parse_target_answer("both of them", ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) == ("Bedroom Desk Lamp", "Bedroom Floor Lamp")
    assert parse_target_answer("both of them", ("A", "B", "C")) is None

    # 3. 'a light on in the hall' is not a request: never by code, handed on with eager or honest decision model.
    for said in ("a light on in the hall", "a lamp on in the office", "a light off in the hall"):
        for client in (None, FakeDecisionClient(), _EagerDecision()):
            home.requests.clear()
            resp = skill.handle(said, _env(home, decision_client=client))
            assert resp.kind == "handon", (said, client, resp)
            if isinstance(client, FakeDecisionClient):
                assert resp.handon_reason == "not_a_request", (said, client, resp)
            assert home.requests == [], (said, client, home.requests)


def test_every_shape_rejects_40_ordinary_words_at_every_position() -> None:
    """Inserting any of 40 ordinary words at any position in any shape prevents code from acting."""
    forty_words = (
        "quickly", "maybe", "just", "really", "very", "already", "today", "tomorrow", "later", "soon",
        "downstairs", "upstairs", "outside", "back", "front", "left", "right", "half", "only", "almost",
        "about", "around", "under", "over", "near", "there", "always", "never", "still", "also",
        "too", "quietly", "slowly", "broken", "new", "old", "big", "small", "actually", "suddenly",
    )
    assert len(forty_words) == 40

    # Every command shape + every target shape (all MUST act by code cleanly before insertion).
    base_shapes: tuple[tuple[str, str | None, str | None], ...] = (
        ("turn on the office lamp", None, None),
        ("switch off the office lamp", None, None),
        ("turn the office lamp off", None, None),
        ("switch the office lamp on", None, None),
        ("office lamp off", None, None),
        ("dim the office lamp", None, None),
        ("dim the office lamp a bit", None, None),
        ("brighten the office lamp a little", None, None),
        ("dim the office lamp a lot", None, None),
        ("make the office lamp brighter", None, None),
        ("make the office lamp dimmer a bit", None, None),
        ("make the office lamp a little warmer", None, None),
        ("make the office lamp cooler a lot", None, None),
        ("office lamp warmer", None, None),
        ("turn the office lamp up", None, None),
        ("turn the office lamp down", None, None),
        ("set the office lamp to 40 percent", None, None),
        ("dim the office lamp to half", None, None),
        ("brighten the office lamp to full", None, None),
        ("turn the office lamp to 30%", None, None),
        ("office lamp to 50 percent", None, None),
        ("office lamp 50 percent", None, None),
        ("turn on the office lamp at 40 percent", None, None),
        ("switch on the office lamp at 40%", None, None),
        ("make the office lamp blue", None, None),
        ("set the office lamp to red", None, None),
        ("turn the office lamp green", None, None),
        ("office lamp amber", None, None),
        ("turn off the kitchen lights", None, None),
        ("turn off the lights in here", "office", None),
        ("turn off the lights in this room", "office", None),
        ("turn off all the lights", None, None),
        ("turn off all of the lights in the house", None, None),
        ("turn off every light", None, None),
        ("dim the office lamp and the den spots to 20 percent", None, None),
        ("turn on the office lamp, den spots, and porch light", None, None),
        # Follow-up shapes (with setup turn).
        ("turn it off", None, "turn on the office lamp"),
        ("40 percent", None, "set the office lamp to 50 percent"),
        ("a bit more", None, "dim the office lamp"),
        ("more", None, "dim the office lamp"),
        ("back on", None, "turn off the office lamp"),
        ("undo that", None, "turn off the office lamp"),
        ("and the hall too", None, "turn on the office lamp"),
    )

    for sentence, room, setup in base_shapes:
        # 1. Confirm base shape acts by code.
        base_home = FakeHome()
        base_skill = LightSkill()
        base_env = _env(base_home, room=room)
        if setup is not None:
            assert base_skill.handle(setup, base_env).kind == "done", (sentence, setup)
            base_home.requests.clear()
        base_resp = base_skill.handle(sentence, base_env)
        assert base_resp.kind == "done" and base_resp.requests_sent, (sentence, base_resp)

        # 2. Confirm inserting any of the 40 words at ANY position never acts by code.
        words = sentence.split()
        for word in forty_words:
            for pos in range(len(words) + 1):
                mutated = " ".join([*words[:pos], word, *words[pos:]])
                home = FakeHome()
                skill = LightSkill()
                env = _env(home, room=room)
                if setup is not None:
                    skill.handle(setup, env)
                    home.requests.clear()
                resp = skill.handle(mutated, env)
                assert resp.kind == "handon" and home.requests == [], (
                    f"code acted on mutated shape: {mutated!r} (from {sentence!r} + {word!r}@{pos}) -> {resp}"
                )

    # 3. Open-form answer follow-up shapes also reject all 40 words at every position.
    for answer in ("the other one", "both", "cancel", "desk", "the first one"):
        words = answer.split()
        for word in forty_words:
            for pos in range(len(words) + 1):
                mutated = " ".join([*words[:pos], word, *words[pos:]])
                assert parse_target_answer(mutated, ("Bedroom Desk Lamp", "Bedroom Floor Lamp")) is None, (
                    f"parse_target_answer matched mutated reply: {mutated!r}"
                )

    # 4. Politeness is allowed at lead/tail, never in the middle.
    for polite in (
        "please turn off the office lamp",
        "could you turn off the office lamp please?",
        "hey, turn off the office lamp for me, thanks",
    ):
        h = FakeHome()
        assert LightSkill().handle(polite, _env(h)).requests_sent == ("turn off the Office Lamp",), polite
    for mid_polite in (
        "turn please off the office lamp",
        "turn off please the office lamp",
        "turn off the please office lamp",
        "turn off the hey office lamp",
    ):
        h = FakeHome()
        assert LightSkill().handle(mid_polite, _env(h)).kind == "handon" and h.requests == [], mid_polite


def test_prompt_required_sentences_and_model_guards() -> None:
    """Explicit tests for every sentence and guard required by the whole-sentence shapes spec."""
    home = FakeHome()
    skill = LightSkill()

    # 1. Joined targets under one verb and one value: sets both to 20% by code.
    r_join = skill.handle("dim the office lamp and the den spots to 20 percent", _env(home))
    assert r_join.kind == "done"
    assert r_join.requests_sent == (
        "set the Office Lamp brightness to 20 percent",
        "set the Den Spots brightness to 20 percent",
    )

    # Target list limit: 3 targets works by code, 4 targets never by code.
    h3 = FakeHome()
    r3 = LightSkill().handle("turn off the office lamp, the den spots, and the hall light", _env(h3))
    assert r3.kind == "done" and len(r3.requests_sent) == 3
    h4 = FakeHome()
    r4 = LightSkill().handle("turn off the office lamp, the den spots, the hall light, and the porch light", _env(h4))
    assert r4.kind == "handon" and h4.requests == []

    # "everything" is NOT in whole-house code list and never switches the whole house via model.
    for client in (None, _AllOffDecision()):
        he = FakeHome()
        re_ = LightSkill().handle("turn off everything", _env(he, decision_client=client))
        assert re_.kind == "handon" and he.requests == [], (client, re_)

    # 2. Follow-ups by code: percent, "a bit more", "the other one", "both", "cancel", undo.
    hf = FakeHome()
    sf = LightSkill()
    assert sf.handle("set the office lamp to 50 percent", _env(hf)).kind == "done"
    hf.requests.clear()
    assert sf.handle("35 percent", _env(hf)).requests_sent == ("set the Office Lamp brightness to 35 percent",)
    hf.requests.clear()
    assert sf.handle("dim the office lamp", _env(hf)).kind == "done"
    hf.requests.clear()
    assert sf.handle("a bit more", _env(hf)).requests_sent == ("set the Office Lamp brightness to 5 percent",)
    hf.requests.clear()
    assert sf.handle("undo that", _env(hf)).kind == "done"
    assert hf.requests == ["turn on the Office Lamp at 15 percent brightness and 3500 kelvin"]

    ha = FakeHome()
    sa = LightSkill()
    assert sa.handle("turn on the bedroom lamp", _env(ha)).kind == "ask"
    assert sa.handle("the other one", _env(ha)).requests_sent == ("turn on the Bedroom Floor Lamp",)
    ha.requests.clear()
    assert sa.handle("turn off the bedroom lamp", _env(ha)).kind == "ask"
    assert sa.handle("both", _env(ha)).requests_sent == ("turn off the Bedroom Desk Lamp", "turn off the Bedroom Floor Lamp")
    ha.requests.clear()
    assert sa.handle("turn on the bedroom lamp", _env(ha)).kind == "ask"
    r_can = sa.handle("cancel", _env(ha))
    assert r_can.kind == "done" and ha.requests == []

    # 4. Model step: whole-house guard refuses every-light answer when sentence is not whole-house/this-room/all-named.
    for sent in (
        "turn off everything in the study",
        "actually turn off all the lights downstairs",
        "turn off all the lights at the back of the house",
    ):
        for client in (None, _AllOffDecision(), FakeDecisionClient()):
            h = FakeHome()
            resp = LightSkill().handle(sent, _env(h, decision_client=client))
            assert resp.kind == "handon" and h.requests == [], (sent, client, resp)

    # 4. Model step: two different action words for the same light is handed on, never half done.
    for sent in (
        "make the den spots warmer and dimmer",
        "make the office lamp brighter and warmer",
        "turn on the den spots and make them warmer",
    ):
        for client in (
            None,
            FakeDecisionClient(),
            _RecordingDecision({"action": "warmer"}, pick_lights=("Den Spots",)),
            _RecordingDecision({"action": "brighter"}, pick_lights=("Office Lamp",)),
        ):
            h = FakeHome()
            resp = LightSkill().handle(sent, _env(h, decision_client=client))
            assert resp.kind == "handon" and h.requests == [], (sent, client, resp)

    # 5. Explicitly forbidden from ever running by code (decision_client=None).
    sofa_home = FakeHome(
        devices=(
            *FakeHome().devices,
            Device("Sofa Lamp", "light", "light.sofa", can=("brightness", "warm or cool white")),
            Device("Sink Light", "light", "light.sink", can=("brightness",)),
        ),
        device_rooms={**FakeHome().device_rooms, "light.sofa": "living room", "light.sink": "kitchen"},
    )
    for never_by_code in (
        "turn off half the kitchen lights",
        "warm the sofa lamp up and the sink light brighter",
        "a light on in the hall",
        "I want a light on in the hall",
    ):
        sofa_home.requests.clear()
        resp = LightSkill().handle(never_by_code, _env(sofa_home))
        assert resp.kind == "handon" and sofa_home.requests == [], (never_by_code, resp)


@pytest.mark.parametrize(("said", "want"), [
    ("brighten the office lamp by 15%", 65), ("dim the office lamp by 25 percent", 25), ("dim the office lamp by twenty percent", 30),
])
def test_a_said_amount_is_the_step_and_not_the_usual_one(said: str, want: int) -> None:
    home = FakeHome()
    LightSkill().handle(said, _env(home))
    assert home.requests == [f"set the Office Lamp brightness to {want} percent"]


@pytest.mark.parametrize("said", ["leave the hall light on", "keep the office lamp off", "leave the kitchen lights on please"])
def test_leave_it_as_it_is_changes_nothing(said: str) -> None:
    home = FakeHome()
    assert LightSkill().handle(said, _env(home, decision_client=_EagerDecision())).kind == "handon"
    assert home.requests == []


def test_now_ten_percent_is_a_follow_up_and_now_with_more_words_is_not() -> None:
    from onmysayso_tools.light_parser import parse_follow_up

    for said in ("10%", "now 10%", "now to 10 percent"):
        assert (fu := parse_follow_up(said)) is not None and fu.percent == 10, said
    for said in ("now", "now 10% of us", "now it's 10 percent likely"):
        assert parse_follow_up(said) is None, said


def test_round5_plain_commands_and_politeness_work_by_code() -> None:
    """Round 5 #1: plain commands with new start/tail politeness and shapes act by code (no model)."""
    # "lights off" / "lights on" act on the lights of this room.
    h_off = FakeHome()
    r_off = LightSkill().handle("lights off", _env(h_off, room="office"))
    assert r_off.kind == "done" and r_off.requests_sent == ("turn off the Office Lamp",)
    h_on = FakeHome()
    r_on = LightSkill().handle("lights on", _env(h_on, room="kitchen"))
    assert r_on.kind == "done" and r_on.requests_sent == ("turn on the Kitchen Ceiling Light", "turn on the Kitchen Strip light")

    for said in (
        "can you turn off all the lights?",
        "could you turn off all the lights?",
        "would you turn off all the lights?",
        "turn off all the lights now",
        "turn off all the lights right now",
        "good night, turn off all the lights",
        "goodnight turn off all the lights",
        "okay, turn off all the lights",
        "ok turn off all the lights",
    ):
        h = FakeHome()
        r = LightSkill().handle(said, _env(h))
        assert r.kind == "done" and len(r.requests_sent) == 9, (said, r)

    for said, want in (
        ("kill the lights", ("turn off the Office Lamp",)),
        ("okay turn off the lights", ("turn off the Office Lamp",)),
        ("ok, shut off the office lamp", ("turn off the Office Lamp",)),
        ("shut the office lamp off", ("turn off the Office Lamp",)),
        ("shut off the hall light now", ("turn off the Hall Light",)),
    ):
        h = FakeHome()
        r = LightSkill().handle(said, _env(h, room="office"))
        assert r.kind == "done" and r.requests_sent == want, (said, r)

    # "Turn everything off" stays with the model / conversation (never lights-only code or whole-house model).
    for client in (None, _AllOffDecision()):
        he = FakeHome()
        re_ = LightSkill().handle("turn everything off", _env(he, decision_client=client))
        assert re_.kind == "handon" and he.requests == [], (client, re_)


def test_round5_upstairs_except_hall_never_turns_off_whole_house() -> None:
    """Round 5 #2: every-light-but-excluded needs a whole-house or this-room scope before the exception."""
    from onmysayso_tools.light_state import ground_picked_targets, safe_lights_for_turn

    home = FakeHome()
    screened = safe_lights_for_turn(home.offered_devices(), home.screening_names(), device_rooms=home.device_rooms)
    all_but_hall = tuple(n for n in screened.by_clean if n != "Hall Light")
    assert len(all_but_hall) == 8

    # Direct ground_picked_targets checks.
    for bad in (
        "turn off all the lights upstairs except the hall light",
        "turn off all the lights upstairs apart from the hall light",
        "turn off all the lights upstairs, but not the hall light",
        "turn off all the lights upstairs, not the hall light",
        "turn off the lights except the hall light",
    ):
        status, _ = ground_picked_targets(bad, all_but_hall, screened, home.device_rooms)
        assert status == "ungrounded", (bad, status)

    # Through LightSkill.handle with a model picking all lights except Hall Light.
    pick_exc = _RecordingDecision({"action": "off"}, pick_lights=all_but_hall)
    for bad in (
        "turn off all the lights upstairs except the hall light",
        "turn off all the lights upstairs apart from the hall light",
        "turn off all the lights upstairs, but not the hall light",
        "turn off all the lights upstairs, not the hall light",
    ):
        for client in (FakeDecisionClient(), pick_exc):
            h = FakeHome()
            r = LightSkill().handle(bad, _env(h, decision_client=client))
            assert r.kind == "handon" and h.requests == [], (bad, client, r)

    # Whole-house before the exception still works.
    ok_status, _ = ground_picked_targets("turn off all the lights except the hall light", all_but_hall, screened, home.device_rooms)
    assert ok_status == "ok"
    h_ok = FakeHome()
    r_ok = LightSkill().handle("turn off all the lights except the hall light", _env(h_ok, decision_client=pick_exc))
    assert r_ok.kind == "done" and len(r_ok.requests_sent) == 8 and not any("Hall Light" in req for req in r_ok.requests_sent)


def test_round5_step_shapes_model_step_and_direction_guard() -> None:
    """Round 5 #3: number + relative word without 'to' is a step; brighter never darkens and dimmer never brightens."""
    # Code shapes (Office Lamp starts at 50%).
    for said, want in (
        ("turn the office lamp up 10 percent", 60),
        ("turn the office lamp up by 10 percent", 60),
        ("turn the office lamp down 10 percent", 40),
        ("turn the office lamp down by 10 percent", 40),
        ("make the office lamp 15 percent brighter", 65),
        ("make the office lamp 15 percent dimmer", 35),
    ):
        h = FakeHome()
        r = LightSkill().handle(said, _env(h))
        assert r.kind == "done" and r.requests_sent == (f"set the Office Lamp brightness to {want} percent",), (said, r)

    # Model step: brighter/dimmer with a number and no "to N" is a step (even if polite/filler pushes to model).
    for said, raw_act, amt, want in (
        ("please just make the office lamp 15 percent brighter", "brighter", "15", 65),
        ("please just make the office lamp 15 percent dimmer", "dimmer", "15", 35),
        ("kindly raise the office lamp 10 percent", "brighter", "10", 60),
        ("kindly lower the office lamp 10 percent", "dimmer", "10", 40),
    ):
        h = FakeHome()
        dec = _RecordingDecision({"action": raw_act, "amount": amt}, pick_lights=("Office Lamp",))
        r = LightSkill().handle(said, _env(h, decision_client=dec))
        assert r.kind == "done" and r.requests_sent == (f"set the Office Lamp brightness to {want} percent",), (said, r)

    # Model step: "to N" stays a target, but direction guard hands on when it moves the wrong way.
    h_wrong_b = FakeHome()
    r_wrong_b = LightSkill().handle(
        "make the office lamp brighter to 15 percent",
        _env(h_wrong_b, decision_client=_RecordingDecision({"action": "brighter", "amount": "15"}, pick_lights=("Office Lamp",))),
    )
    assert r_wrong_b.kind == "handon" and h_wrong_b.requests == []

    h_wrong_d = FakeHome()
    r_wrong_d = LightSkill().handle(
        "make the office lamp dimmer to 80 percent",
        _env(h_wrong_d, decision_client=_RecordingDecision({"action": "dimmer", "amount": "80"}, pick_lights=("Office Lamp",))),
    )
    assert r_wrong_d.kind == "handon" and h_wrong_d.requests == []

    # Model returning "set" on a step-word sentence without "to N" also treats it as a step.
    h_set = FakeHome()
    r_set = LightSkill().handle(
        "please just make the office lamp 15 percent brighter",
        _env(h_set, decision_client=_RecordingDecision({"action": "set", "amount": "15"}, pick_lights=("Office Lamp",))),
    )
    assert r_set.kind == "done" and r_set.requests_sent == ("set the Office Lamp brightness to 65 percent",)


def test_round5_plural_fixture_noun_filters_room_lights() -> None:
    """Round 5 #4: 'lamps'/'spots'/'strips' in a room mean lights with that word; none -> hand on; 'lights' -> all."""
    base = FakeHome()
    home = FakeHome(
        devices=(
            *base.devices,
            Device("Bedroom Ceiling Light", "light", "light.bedroom_ceiling", can=("brightness",)),
        ),
        device_rooms={**base.device_rooms, "light.bedroom_ceiling": "bedroom"},
    )
    r_lamps = LightSkill().handle("turn on the bedroom lamps", _env(home))
    assert r_lamps.kind == "done"
    assert r_lamps.requests_sent == ("turn on the Bedroom Desk Lamp", "turn on the Bedroom Floor Lamp")

    home.requests.clear()
    r_lights = LightSkill().handle("turn on the bedroom lights", _env(home))
    assert r_lights.kind == "done"
    assert set(r_lights.requests_sent) == {
        "turn on the Bedroom Desk Lamp",
        "turn on the Bedroom Floor Lamp",
        "turn on the Bedroom Ceiling Light",
    }

    home.requests.clear()
    r_strips = LightSkill().handle("turn on the kitchen strips", _env(home))
    assert r_strips.kind == "done" and r_strips.requests_sent == ("turn on the Kitchen Strip light",)

    # None with that noun in the room -> hand on (with or without decision model).
    for client in (None, FakeDecisionClient()):
        for missing in ("turn on the bedroom strips", "turn on the bedroom spots", "turn on the kitchen lamps"):
            home.requests.clear()
            r_miss = LightSkill().handle(missing, _env(home, decision_client=client))
            assert r_miss.kind == "handon" and home.requests == [], (missing, client, r_miss)


def test_round5_the_light_blue_answers_colour_question() -> None:
    """Round 5 #5: 'the light blue' answers 'Which colour for the Office Lamp?' and is never a new request."""
    from onmysayso_tools.light_skill import _is_full_light_request

    assert _is_full_light_request("the light blue") is False
    assert _is_full_light_request("turn on the hall light") is True
    assert _is_full_light_request("lights off") is True

    home, skill = FakeHome(), LightSkill()
    resp = skill.handle(
        "make the office lamp rainbow coloured",
        _env(home, room="kitchen", decision_client=_RecordingDecision({"action": "colour"}, pick_lights=("Office Lamp",))),
    )
    assert (resp.kind, resp.spoken, home.requests) == ("ask", "Which colour for the Office Lamp?", [])
    ans = skill.handle("the light blue", _env(home, room="kitchen"))
    assert ans.kind == "done" and ans.requests_sent == ("set the Office Lamp to blue",)
    assert home.requests == ["set the Office Lamp to blue"]


class _Says:
    """A decision model that gives one action and one amount; for the lights with ``only`` in the question, else for all."""

    def __init__(self, action: str, amount: str | None = None, only: str | tuple[str, ...] = "") -> None:
        self.action, self.amount, self.only = action, amount, (only,) if isinstance(only, str) else only

    def choose_many(self, questions: Mapping[str, ChoiceQuestion], _state: Mapping[str, Any]) -> Mapping[str, str | None]:
        out: dict[str, str | None] = {"change_now": "now", "only_lights": "only_lights", "amount": self.amount}
        for n, q in questions.items():
            if n.startswith("target_"):
                out[n] = self.action if any(o in q.instructions for o in self.only) else "not_meant"
        return {n: out.get(n) for n in questions}


@pytest.mark.parametrize(("said", "action", "amount", "want"), [
    ("turn the office lamp down to half", "set", "50", 50), ("turn the office lamp down to half", "dimmer", "50", 50),
    ("turn the office lamp down to about 30 percent", "set", "30", 30), ("turn the office lamp down to just 30%", "dimmer", "30", 30),
    ("could you maybe turn the office lamp up by another 10%", "brighter", "10", 60), ("the office lamp 15 percent brighter if you can", "set", "15", 65),
    ("set the office lamp at 30 percent if you can", "set", "30", 30), ("kindly raise the office lamp 10 percent", "brighter", "10", 60),
    ("kindly lower the office lamp to 10 percent", "dimmer", "10", 10),
    ("set the office lamp to no more than 20 percent", "set", "20", None), ("dim the office lamp 10 percent or so", "dimmer", "10", None),
    ("turn the office lamp up 10 percent or so", "dimmer", "10", None), ("dim the office lamp 10 percent or so", "dimmer", None, None),
])
def test_a_number_is_a_step_only_next_to_its_direction(said: str, action: str, amount: str | None, want: int | None) -> None:
    home = FakeHome()
    resp = LightSkill().handle(said, _env(home, decision_client=_Says(action, amount, only="Office Lamp")))
    if want is None:
        assert resp.kind == "handon" and home.requests == [], resp
    else:
        assert home.requests == [f"set the Office Lamp brightness to {want} percent"] or (want == 50 and home.requests == []), resp


@pytest.mark.parametrize("said", ["turn off all the lights except upstairs", "turn off all the lights except the ones upstairs", "turn off all the lights but not the attic"])
def test_an_exception_that_leaves_nothing_out_is_not_carried_out(said: str) -> None:
    home = FakeHome()
    assert LightSkill().handle(said, _env(home, decision_client=_Says("off"))).kind == "handon"
    assert home.requests == []


@pytest.mark.parametrize(("said", "action", "amount"), [
    ("set the office lamp to half and the den spots to 30 percent", "set", "30"), ("put the office lamp on full and the den spots at 20 percent", "set", "20"),
    ("turn the office lamp down to half and the den spots up 10 percent", "set", "50"),
    ("turn up the office lamp 10 percent", "set", "10"), ("turn up the office lamp 10 percent", "brighter", "10"),
    ("could you brighten the office lamp 10 percent or so", "set", "10"),
    ("increase the office lamp 10 percent", "set", "10"), ("decrease the brightness of the office lamp 10 percent", "set", "10"),
    ("make the office lamp 10 percent darker", "set", "10"), ("add 10 percent to the office lamp", "set", "10"),
    ("take 10 percent off the office lamp", "set", "10"), ("set the office lamp twenty and the den spots thirty", "set", "30"),
    ("set the office lamp to max and the den spots to a quarter", "set", "100"),
])
def test_two_amounts_or_an_unclear_one_are_handed_on(said: str, action: str, amount: str) -> None:
    home = FakeHome()
    named = tuple(n for n in ("Office Lamp", "Den Spots") if n.lower() in said)
    resp = LightSkill().handle(said, _env(home, decision_client=_Says(action, amount, only=named)))
    assert resp.kind == "handon" and home.requests == [], resp


@pytest.mark.parametrize("said", ["undo that", "put it back how it was"])
def test_no_undo_of_the_lights_once_something_else_was_changed(said: str) -> None:
    home, skill = FakeHome(), LightSkill()
    env = _env(home, decision_client=_RecordingDecision({"action": "undo"}, pick_lights=("Hall Light",)))
    skill.handle("turn on the hall light", env)
    for changed in (True, True):  # the lights' own turn, then an alarm
        skill.form_store.end_turn(env.key, changed=changed)
    home.requests.clear()
    assert skill.handle(said, env).kind == "handon" and home.requests == []


def test_adding_a_light_after_something_else_undoes_only_the_new_one() -> None:
    home, skill = FakeHome(), LightSkill()
    env = _env(home)
    skill.handle("turn on the hall light", env)
    for changed in (True, True):
        skill.form_store.end_turn(env.key, changed=changed)
    skill.handle("and the office lamp too", env)
    home.requests.clear()
    skill.handle("undo that", env)
    assert home.requests and all("Office Lamp" in request for request in home.requests), home.requests
