"""Tests for the general form contract (onmysayso_tools.form) using a kitchen scale form."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

import pytest
from onmysayso_tools.form import (
    OPEN_FORM_TTL_S,
    Ask,
    ChoiceQuestion,
    Field,
    FieldLimits,
    FieldType,
    Form,
    FormContext,
    FormKey,
    FormStore,
    HandOn,
    HandOnCounter,
    OpenForm,
    Ready,
    fill_form,
    parse_bool_text,
    parse_colour_text,
    parse_duration_text,
    parse_name_text,
    parse_number_text,
    validate_field_value,
)
from onmysayso_tools.skill_spec import Skill, SkillResult, SkillStatus
from onmysayso_voice.speakerid.access import Cap


def _scale_units(_ctx: FormContext) -> Mapping[str, str]:
    return {"grams": "Grams (g)", "ounces": "Ounces (oz)", "ml": "Millilitres (ml)"}


def _scale_modes(_ctx: FormContext) -> Mapping[str, str]:
    return {"weigh": "Weigh normally", "tare": "Zero and tare", "hold": "Hold reading"}


def _parse_scale(text: str, _ctx: FormContext, existing: OpenForm | None) -> dict[str, Any] | HandOn:
    lower = text.lower().strip()
    if "recipe" in lower:
        return HandOn("not_scale")
    out: dict[str, Any] = {}
    if "tare" in lower or "zero" in lower:
        out["mode"] = "tare"
    elif "hold" in lower:
        out["mode"] = "hold"
    elif "weigh" in lower:
        out["mode"] = "weigh"
    for unit in ("grams", "ounces", "ml"):
        if unit in lower or (unit == "grams" and re.search(r"\bg\b", lower)):
            out["unit"] = unit
    if m := re.search(r"\b(\d+(?:\.\d+)?)\s*(?:g|grams|ounces|ml)\b", lower):
        out["target_weight"] = float(m.group(1))
    elif existing is not None and existing.asked_field == "target_weight":
        num = parse_number_text(lower)
        if num is not None:
            out["target_weight"] = num
    if m := re.search(r"\bfor\s+(\d+\s+(?:second|minute|hour)s?)\b", lower):
        dur = parse_duration_text(m.group(1))
        if dur is not None:
            out["hold_for"] = dur
    if m := re.search(r"\blabel(?:ed)?\s+([a-z0-9 ]{1,30})$", lower):
        name = parse_name_text(m.group(1), FieldLimits(max_length=20, max_words=3))
        if name is not None:
            out["label"] = name
    if "backlight" in lower:
        colour = parse_colour_text(lower)
        if colour is not None:
            out["backlight"] = colour
    if "auto off" in lower:
        b = parse_bool_text("yes" if "no " not in lower else "no")
        if b is not None:
            out["auto_off"] = b
    return out


KITCHEN_SCALE_FORM = Form(
    name="kitchen_scale",
    fields=(
        Field("mode", FieldType.CHOICE, "Should I weigh, tare, or hold?", required=True, options=_scale_modes),
        Field("unit", FieldType.CHOICE, "Which unit: grams, ounces, or ml?", required=True, options=_scale_units),
        Field(
            "target_weight",
            FieldType.NUMBER,
            "What target weight?",
            required=True,
            limits=FieldLimits(min_value=1, max_value=5000),
        ),
        Field(
            "hold_for",
            FieldType.DURATION,
            "How long should I hold it?",
            required=False,
            default=30,
            limits=FieldLimits(min_value=5, max_value=600),
        ),
        Field("backlight", FieldType.COLOUR, "Which backlight colour?", required=False, default="white"),
        Field("auto_off", FieldType.BOOL, "Turn off automatically?", required=False, default=True),
        Field(
            "label",
            FieldType.NAME,
            "What label?",
            required=False,
            limits=FieldLimits(max_length=20, max_words=3),
        ),
    ),
    allow_chat_model=False,
    parse=_parse_scale,
)


class _RecordingDecisionClient:
    def __init__(self, reply: Mapping[str, str | None] | None) -> None:
        self.reply = reply
        self.calls: list[tuple[dict[str, ChoiceQuestion], dict[str, Any]]] = []

    def choose_many(
        self,
        questions: Mapping[str, ChoiceQuestion],
        state: Mapping[str, Any],
    ) -> Mapping[str, str | None] | None:
        self.calls.append((dict(questions), dict(state)))
        return self.reply


class _StubSmallModel:
    def __init__(self, reply: Mapping[str, Any] | None) -> None:
        self.reply = reply
        self.calls = 0

    def extract(
        self,
        _text: str,
        _form: Form,
        _open_fields: tuple[Field, ...],
        _options: Mapping[str, Mapping[str, str]],
    ) -> Mapping[str, Any] | None:
        self.calls += 1
        return self.reply


def _ctx(device: str = "dev_1", person: str = "person_a") -> FormContext:
    return FormContext(key=FormKey(device=device, person=person))


def test_kitchen_scale_code_step_fills_all_field_types_and_defaults() -> None:
    out = fill_form(
        KITCHEN_SCALE_FORM,
        "weigh 250 grams for 2 minutes backlight blue label flour",
        ctx=_ctx(),
    )
    assert isinstance(out, Ready)
    assert out.args == {
        "mode": "weigh",
        "unit": "grams",
        "target_weight": 250.0,
        "hold_for": 120,
        "backlight": "blue",
        "auto_off": True,
        "label": "flour",
    }


def test_field_parsers_and_limits_under_and_past() -> None:
    weight = KITCHEN_SCALE_FORM.field("target_weight")
    assert weight is not None
    assert validate_field_value(weight, 5000) is True
    assert validate_field_value(weight, 5001) is False
    assert validate_field_value(weight, 1) is True
    assert validate_field_value(weight, 0) is False
    assert validate_field_value(weight, float("nan")) is False
    assert validate_field_value(weight, float("inf")) is False
    assert validate_field_value(weight, True) is False

    dur = KITCHEN_SCALE_FORM.field("hold_for")
    assert dur is not None
    assert validate_field_value(dur, 600) is True
    assert validate_field_value(dur, 601) is False
    assert validate_field_value(dur, 5) is True
    assert validate_field_value(dur, 4) is False

    label = KITCHEN_SCALE_FORM.field("label")
    assert label is not None
    assert validate_field_value(label, "a" * 20) is True
    assert validate_field_value(label, "a" * 21) is False
    assert validate_field_value(label, "one two three") is True
    assert validate_field_value(label, "one two three four") is False

    assert parse_duration_text("half a minute") == 30
    assert parse_duration_text("1 minute and 30 seconds") == 90
    assert parse_duration_text("garbage") is None
    assert parse_bool_text("yes") is True
    assert parse_bool_text("no") is False
    assert parse_bool_text("maybe") is None
    assert parse_colour_text("warm white") == "warm white"
    assert parse_colour_text("notacolour") is None
    assert parse_number_text("twenty-five") == 25.0
    assert parse_number_text("42%") == 42.0


def test_decision_model_gets_all_open_choices_in_one_request() -> None:
    client = _RecordingDecisionClient({"mode": "weigh", "unit": "ounces"})
    out = fill_form(
        KITCHEN_SCALE_FORM,
        "measure out 100",
        ctx=_ctx(),
        decision_client=client,
    )
    # Both mode and unit were sent as separate questions in ONE call.
    assert len(client.calls) == 1
    questions, _state = client.calls[0]
    assert set(questions) == {"mode", "unit"}
    assert set(questions["mode"].options) == {"weigh", "tare", "hold"}
    assert set(questions["unit"].options) == {"grams", "ounces", "ml"}
    # target_weight is still open, so filler advances to ask step.
    assert isinstance(out, Ask)
    assert out.form.asked_field == "target_weight"
    assert out.form.values["mode"] == "weigh"
    assert out.form.values["unit"] == "ounces"


def test_decision_model_cannot_inject_unoffered_choice_or_none() -> None:
    client = _RecordingDecisionClient({"mode": "invented", "unit": "none"})
    out = fill_form(
        KITCHEN_SCALE_FORM,
        "measure out 100",
        ctx=_ctx(),
        decision_client=client,
    )
    assert isinstance(out, Ask)
    assert "mode" not in out.form.values
    assert "unit" not in out.form.values


def test_empty_live_options_rejects_invented_values() -> None:
    empty_form = Form(
        name="empty_choice",
        fields=(Field("pick", FieldType.CHOICE, "Which one?", options=lambda _c: {}),),
    )
    stub = _StubSmallModel({"pick": "sneaky"})
    out = fill_form(empty_form, "do it", ctx=_ctx(), small_model=stub, allow_ask=False)
    assert isinstance(out, HandOn)
    assert out.reason == "unfilled"


def test_small_model_step_and_chat_handon_rules() -> None:
    stub = _StubSmallModel({"mode": "weigh", "unit": "grams", "target_weight": 500})
    out = fill_form(KITCHEN_SCALE_FORM, "do the flour", ctx=_ctx(), small_model=stub)
    assert stub.calls == 1
    assert isinstance(out, Ready)
    assert out.args["target_weight"] == 500

    # Without allow_ask and allow_chat_model=False -> HandOn("unfilled")
    handons = HandOnCounter()
    out_no_chat = fill_form(KITCHEN_SCALE_FORM, "do it", ctx=_ctx(), allow_ask=False, handons=handons)
    assert out_no_chat == HandOn("unfilled")

    chat_form = Form(
        name="chat_scale",
        fields=KITCHEN_SCALE_FORM.fields,
        allow_chat_model=True,
        parse=_parse_scale,
    )
    out_chat = fill_form(chat_form, "do it", ctx=_ctx(), allow_ask=False, handons=handons)
    assert out_chat == HandOn("needs_chat_model")


def test_open_form_persists_one_minute_per_device_and_person_and_takes_changes() -> None:
    now = [100.0]
    store = FormStore(ttl_s=OPEN_FORM_TTL_S, clock=lambda: now[0])

    # First turn fills mode + unit, missing target_weight -> Ask
    out1 = fill_form(KITCHEN_SCALE_FORM, "weigh in grams", ctx=_ctx("dev_a", "person_1"), store=store, clock=lambda: now[0])
    assert isinstance(out1, Ask)
    assert out1.form.asked_field == "target_weight"

    # Different device or person does NOT see person_1's open form on dev_a.
    assert store.get(FormKey("dev_b", "person_1")) is None
    assert store.get(FormKey("dev_a", "person_2")) is None

    # Just under 60s: still open, takes change of unit + supplies target_weight -> Ready
    now[0] = 159.0
    out2 = fill_form(KITCHEN_SCALE_FORM, "actually 200 ounces", ctx=_ctx("dev_a", "person_1"), store=store, clock=lambda: now[0])
    assert isinstance(out2, Ready)
    assert out2.args["mode"] == "weigh"
    assert out2.args["unit"] == "ounces"
    assert out2.args["target_weight"] == 200.0
    assert store.get(FormKey("dev_a", "person_1")) is None

    # Open again, advance past 60s -> expired
    fill_form(KITCHEN_SCALE_FORM, "weigh in grams", ctx=_ctx("dev_a", "person_1"), store=store, clock=lambda: now[0])
    now[0] += OPEN_FORM_TTL_S + 0.1
    assert store.get(FormKey("dev_a", "person_1")) is None


def test_handon_logs_reason_and_count_without_spoken_words(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    secret_phrase = "find me a sourdough recipe right now"
    handons = HandOnCounter()
    out1 = fill_form(KITCHEN_SCALE_FORM, secret_phrase, ctx=_ctx(), handons=handons)
    out2 = fill_form(KITCHEN_SCALE_FORM, secret_phrase, ctx=_ctx(), handons=handons)
    assert out1 == HandOn("not_scale")
    assert out2 == HandOn("not_scale")
    assert handons.count("kitchen_scale", "not_scale") == 2
    assert handons.total("kitchen_scale") == 2
    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "form_handon form=kitchen_scale reason=not_scale count=1" in joined
    assert "form_handon form=kitchen_scale reason=not_scale count=2" in joined
    assert "sourdough" not in joined
    assert secret_phrase not in joined


def test_handon_rejects_empty_reason_and_skill_accepts_optional_form() -> None:
    with pytest.raises(ValueError, match="reason"):
        HandOn("")
    with pytest.raises(ValueError, match="reason"):
        HandOn("   ")

    s_with_form = Skill(
        name="kitchen_scale",
        description="Control a kitchen scale.",
        examples=("weigh 200 grams",),
        read_args=lambda _t: None,
        run=lambda _a, _c: SkillResult(SkillStatus.OK),
        speak=lambda _r: "ok",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
        form=KITCHEN_SCALE_FORM,
    )
    assert s_with_form.form is KITCHEN_SCALE_FORM

    s_without_form = Skill(
        name="plain_skill",
        description="No form declared.",
        examples=("hi",),
        read_args=lambda _t: {},
        run=lambda _a, _c: SkillResult(SkillStatus.OK),
        speak=lambda _r: "ok",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    assert s_without_form.form is None

    with pytest.raises(ValueError, match="Form"):
        Skill(
            name="bad_form",
            description="Invalid form.",
            examples=("hi",),
            read_args=lambda _t: None,
            run=lambda _a, _c: SkillResult(SkillStatus.OK),
            speak=lambda _r: "ok",
            cap=Cap.LOCAL_ANSWER,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
            form="not-a-form",  # type: ignore[arg-type]
        )


def test_form_module_mentions_no_lights() -> None:
    from pathlib import Path

    text = Path("libs/onmysayso-tools/src/onmysayso_tools/form.py").read_text(encoding="utf-8").lower()
    assert not re.search(r"\b(?:lights?|lamps?)\b", text)
