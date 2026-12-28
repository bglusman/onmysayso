"""Unit tests for light_routes declarations, model/exact target picking, builtin registration, and strict safety rules."""

from __future__ import annotations

import pytest

from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes
from onmysayso_tools.home import HOME_TOOL, REFUSED_LOCKS, REFUSED_PEOPLE, REFUSED_UNSCREENED, RESTRICTED_AFFECTED
from onmysayso_tools.light_routes import (
    LIGHT_OFF_ROUTE,
    LIGHT_ON_ROUTE,
    LIGHT_ROUTES,
    make_light_routes,
    parse_light_off_args,
    parse_light_on_args,
    prepare_light_off_choice,
    prepare_light_on_choice,
    resolve_light_off_choice,
    resolve_light_on_choice,
    speak_light_result,
)
from onmysayso_tools.outcome import Changed, Looked, Unsure, Untried
from onmysayso_tools.skill_spec import (
    ChoiceRequest,
    Skill,
    SkillChoice,
    SkillRegistry,
    SkillResult,
    SkillStatus,
    safe_prepare_choice,
    safe_read_args,
    safe_resolve_choice,
)
from onmysayso_voice.speakerid.access import Cap

OFFERED: tuple[tuple[str, str], ...] = (
    ("Kitchen Lights", "light"),
    ("Office Lamp", "light"),
    ("Den Spots", "light"),
    ("Bedroom Desk Lamp", "light"),
    ("Bedroom Floor Lamp", "light"),
    ("Hall Fan", "fan"),
    ("Porch Plug", "switch"),
    ("Front Door", "lock"),
    ("Garage Door", "cover"),
    ("Entry Camera", "camera"),
    ("Front Door Light", "light"),
    ("Alarm Status Light", "light"),
)

SAFE_LIGHT_OPTIONS: dict[str, str] = {
    "Kitchen Lights": "Kitchen Lights",
    "Office Lamp": "Office Lamp",
    "Den Spots": "Den Spots",
    "Bedroom Desk Lamp": "Bedroom Desk Lamp",
    "Bedroom Floor Lamp": "Bedroom Floor Lamp",
}


def test_builtin_routes_loads_lights_default_model_and_exact_modes() -> None:
    assert "lights" in BUILTIN_ROUTE_NAMES
    assert load_builtin_routes(("lights",)) == LIGHT_ROUTES
    assert [r.name for r in LIGHT_ROUTES] == ["light_on", "light_off"]
    for route in LIGHT_ROUTES:
        assert route.tool == HOME_TOOL
        assert route.run is None
        assert route.cap is Cap.DEVICE_CONTROL
        assert route.changes is True
        assert route.egress is False
        assert route.allow_private is False
        assert route.allow_guest is False
        assert route.allow_child is False
        assert route.retry_on_miss is False
        assert route.read_args("turn off the kitchen lights") is None
        assert route.read_offered is None
        assert route.choice is not None

    exact_routes = load_builtin_routes(("lights",), target_picker="exact")
    assert [r.name for r in exact_routes] == ["light_on", "light_off"]
    for route in exact_routes:
        assert route.choice is None
        assert route.read_offered is not None
        assert route.cap is Cap.DEVICE_CONTROL
        assert route.allow_private is False
        assert route.allow_guest is False
        assert route.allow_child is False
        assert route.retry_on_miss is False

    with pytest.raises(ValueError, match="target_picker"):
        make_light_routes(target_picker="guess")
    with pytest.raises(ValueError, match="target_picker"):
        load_builtin_routes(("lights",), target_picker="guess")

    reg = SkillRegistry(LIGHT_ROUTES)
    assert len(reg.all()) == 2


def test_skill_choice_validation_and_safe_wrappers() -> None:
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
    with pytest.raises(ValueError, match="SkillChoice"):
        Skill(
            name="bad_choice",
            description="Invalid choice field.",
            examples=("test",),
            read_args=lambda _t: None,
            choice="not-a-choice",  # type: ignore[arg-type]
            run=lambda _a, _c: SkillResult(SkillStatus.OK),
            speak=lambda _r: "ok",
            cap=Cap.LOCAL_ANSWER,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
        )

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
    assert safe_prepare_choice(crashing, "x", offered=OFFERED) is None
    assert safe_resolve_choice(crashing, "x", offered=OFFERED, picked="a") is None

    wrong_type = Skill(
        name="wrong_type",
        description="Returns wrong types from choice callbacks.",
        examples=("test",),
        read_args=lambda _t: None,
        choice=SkillChoice(
            prepare=lambda _t, _o: {"options": {}},  # type: ignore[return-value]
            resolve=lambda _t, _o, _p: "not-a-mapping",  # type: ignore[return-value]
        ),
        run=lambda _a, _c: SkillResult(SkillStatus.OK),
        speak=lambda _r: "ok",
        cap=Cap.LOCAL_ANSWER,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    assert safe_prepare_choice(wrong_type, "x", offered=OFFERED) is None
    assert safe_resolve_choice(wrong_type, "x", offered=OFFERED, picked="a") is None

    exact_on, exact_off = make_light_routes(target_picker="exact")
    assert safe_read_args(exact_on, "turn on the kitchen lights", offered=OFFERED) == {
        "request": "turn on the Kitchen Lights",
    }
    assert safe_read_args(exact_off, "turn off the office lamp", offered=OFFERED) == {
        "request": "turn off the Office Lamp",
    }
    assert safe_read_args(LIGHT_ON_ROUTE, "turn on the kitchen lights", offered=OFFERED) is None
    assert safe_read_args(LIGHT_OFF_ROUTE, "turn off the office lamp", offered=OFFERED) is None


def test_model_choice_offers_only_safe_light_names_and_keeps_word_light() -> None:
    req = prepare_light_off_choice("lights off in the den", OFFERED)
    assert req is not None
    assert dict(req.options) == SAFE_LIGHT_OPTIONS
    assert "Hall Fan" not in req.options
    assert "Porch Plug" not in req.options
    assert "Front Door" not in req.options
    assert "Garage Door" not in req.options
    assert "Entry Camera" not in req.options
    assert "Front Door Light" not in req.options
    assert "Alarm Status Light" not in req.options
    assert "none" not in req.options

    assert resolve_light_off_choice("lights off in the den", OFFERED, "Den Spots") == {
        "request": "turn off the Den Spots",
    }
    assert resolve_light_on_choice("lights on in the den", OFFERED, "Den Spots") == {
        "request": "turn on the Den Spots",
    }
    assert resolve_light_off_choice("turn off the kitchen lights", OFFERED, "Kitchen Lights") == {
        "request": "turn off the Kitchen Lights",
    }
    assert resolve_light_on_choice("turn on the office lamp", OFFERED, "Office Lamp") == {
        "request": "turn on the Office Lamp",
    }
    # Non-light, restricted, or unknown picks are rejected at resolve time too.
    assert resolve_light_off_choice("lights off in the den", OFFERED, "Hall Fan") is None
    assert resolve_light_off_choice("lights off in the den", OFFERED, "Front Door") is None
    assert resolve_light_off_choice("lights off in the den", OFFERED, "Front Door Light") is None
    assert resolve_light_off_choice("lights off in the den", OFFERED, "Not A Light") is None

    # Room-named light always keeps the word "light" so HA cannot target speakers or the whole area.
    room_only = (("Den", "light"),)
    assert resolve_light_off_choice("lights off in the den", room_only, "Den") == {
        "request": "turn off the Den light",
    }
    assert parse_light_off_args("turn off the den", room_only) == {
        "request": "turn off the Den light",
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("turn on the kitchen lights", {"request": "turn on the Kitchen Lights"}),
        ("switch on the office lamp", {"request": "turn on the Office Lamp"}),
        ("power the den spots on", {"request": "turn on the Den Spots"}),
        ("please, turn on my office lamp!", {"request": "turn on the Office Lamp"}),
        ("flip on the bedroom desk lamp", {"request": "turn on the Bedroom Desk Lamp"}),
    ],
)
def test_exact_on_accepts_plain_verb_and_full_name_only(text: str, expected: dict[str, str]) -> None:
    assert parse_light_on_args(text, OFFERED) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("turn off the kitchen lights", {"request": "turn off the Kitchen Lights"}),
        ("switch off the office lamp", {"request": "turn off the Office Lamp"}),
        ("turn the den spots off please", {"request": "turn off the Den Spots"}),
        ("turn off the bedroom desk lamp", {"request": "turn off the Bedroom Desk Lamp"}),
    ],
)
def test_exact_off_accepts_plain_verb_and_full_name_only(text: str, expected: dict[str, str]) -> None:
    assert parse_light_off_args(text, OFFERED) == expected


@pytest.mark.parametrize(
    "text",
    [
        # Partial or indirect wording is rejected in exact mode
        "turn on the den",
        "lights on in the den",
        "lights off in the den",
        "kitchen lights off please",
        "office lamp off",
        "turn off the kitchen light",
        # Non-plain verbs are rejected in exact mode
        "kill the kitchen lights",
        "douse the office lamp",
        "flick on the office lamp",
    ],
)
def test_exact_mode_rejects_partial_verbless_and_nonplain_verbs(text: str) -> None:
    assert parse_light_on_args(text, OFFERED) is None
    assert parse_light_off_args(text, OFFERED) is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        # Dropped get / out forms (both modes)
        "get the office lamp on",
        "get the office lamp off",
        "get the office lamp out",
        "get the office lamp",
        "could you get the office lamp",
        "get the lights",
        "get the lights in the den",
        "get the den off",
        "get the office on",
        "put out the kitchen lights",
        "turn out the office lamp",
        "turn the lights out in the den",
        "lights out in the den",
        "lights out in the den please",
        "the porch light out",
        "kitchen light out",
        "switch out the office lamp",
        # Bare / unspecified light
        "lights off",
        "turn off the lights",
        "hit the office lamp",
        "lights on",
        # Unknown verb / missing light noun on direct off
        "get the office",
        "get the mail",
        "kill the office",
        "cut the kitchen",
        # Locks, covers, security/people
        "turn off the front door",
        "could you get the front door",
        "turn off the garage door",
        "lights off in the garage",
        "turn off the entry camera",
        "turn off the front door light",
        "turn off the alarm status light",
        "shut off the kitchen lights",
        "close the kitchen lights",
        # Compound / multi-sentence
        "turn off the kitchen lights and the office lamp",
        "turn off the kitchen lights. Turn on the office lamp",
        "lights off in the den, and in the kitchen",
        "turn off both kitchen lights",
        "turn off all the lights",
        # Timed / scheduled
        "lights off in 5 minutes",
        "lights off in five minutes",
        "turn off the kitchen lights at 9",
        "turn off the kitchen lights tonight",
        "turn off the kitchen lights tomorrow",
        "turn off the kitchen lights later",
        "lights off in the den in a minute",
        "lights off in the morning",
        "turn off the porch light next week",
        "turn off the porch light next weekend",
        "turn off the porch light shortly",
        "turn off the porch light momentarily",
        "turn off the porch light eventually",
        "turn off the porch light on monday",
        "turn off the porch light sometime",
        "turn off the porch light monthly",
        # Character, digit, word-count, and second-sentence guards
        "kill the office lamp, kitchen lights",
        "kill lamp 2",
        "turn off the big tall brass corner floor reading lamp",
        "turn off the office lamp. goodbye",
        # Conditional / preference / dim
        "turn off the kitchen lights if I leave",
        "turn off the kitchen lights when you can",
        "maybe turn off the kitchen lights",
        "dim the kitchen lights",
        "set the kitchen lights to 50%",
        "keep the kitchen lights off",
        "leave the office lamp on",
        # Negated
        "don't turn off the kitchen lights",
        "do not turn on the office lamp",
        "never turn off the den spots",
        "not the kitchen lights",
        "don’t get the office lamp",
        # Questions
        "kitchen lights off?",
        "are the kitchen lights on?",
        "did you turn off the office lamp?",
        "why are the den lights on?",
        "could you get the office lamp?",
        # Pronouns / references
        "turn it off",
        "get it",
        "turn them off",
        "turn that off",
        "turn off the other one",
        "turn off the other lamp",
        # Contradictory directions
        "turn on the kitchen lights off",
        "turn off the kitchen lights on",
    ],
)
def test_both_modes_refuse_dropped_and_doubtful_requests(text: str) -> None:
    assert parse_light_on_args(text, OFFERED) is None
    assert parse_light_off_args(text, OFFERED) is None
    assert prepare_light_on_choice(text, OFFERED) is None
    assert prepare_light_off_choice(text, OFFERED) is None


def test_cross_direction_requests_are_rejected() -> None:
    assert parse_light_off_args("turn on the kitchen lights", OFFERED) is None
    assert parse_light_on_args("turn off the kitchen lights", OFFERED) is None
    assert prepare_light_off_choice("turn on the kitchen lights", OFFERED) is None
    assert prepare_light_on_choice("turn off the kitchen lights", OFFERED) is None


def test_duplicate_offered_light_names_are_excluded_and_refused() -> None:
    dups = (("Den Spots", "light"), ("den spots", "light"))
    assert parse_light_off_args("turn off the den spots", dups) is None
    assert prepare_light_off_choice("turn off the den spots", dups) is None
    assert prepare_light_off_choice("lights off in the den", dups) is None

    dups_with_other = (("Ceiling Light", "light"), ("Ceiling Light", "light"), ("Office Lamp", "light"))
    assert parse_light_off_args("turn off the ceiling light", dups_with_other) is None
    assert prepare_light_off_choice("turn off the ceiling light", dups_with_other) is None
    req = prepare_light_off_choice("turn off the office lamp", dups_with_other)
    assert req is not None
    assert dict(req.options) == {"Office Lamp": "Office Lamp"}

    singular_plural_dup = (("Kitchen Light", "light"), ("Kitchen Lights", "light"))
    assert parse_light_off_args("turn off the kitchen lights", singular_plural_dup) is None
    assert prepare_light_off_choice("turn off the kitchen lights", singular_plural_dup) is None

    hall_dups = (("Hall Light", "light"), ("hall light", "light"), ("Office Lamp", "light"))
    assert prepare_light_off_choice("lights off in the hall", hall_dups) is None


def test_mixed_light_noun_blocks_ambiguous_targets_but_not_plain_non_lights() -> None:
    # Blocked duplicate 'Office Spots' and light-named switch 'Kitchen Lamp' block different spoken light nouns.
    mixed = (
        ("Office Lamp", "light"),
        ("Office Spots", "light"),
        ("office spots", "light"),
        ("Kitchen Light", "light"),
        ("Kitchen Lamp", "switch"),
        ("Hall Light", "light"),
        ("Hall Fan", "fan"),
    )
    assert prepare_light_off_choice("turn off the office light", mixed) is None
    assert prepare_light_off_choice("turn off the kitchen light", mixed) is None
    # Plain non-light ('Hall Fan') without a light noun does not block 'Hall Light'.
    hall_req = prepare_light_off_choice("turn off the hall light", mixed)
    assert hall_req is not None
    assert "Hall Light" in hall_req.options


def test_light_named_none_is_excluded_and_refused() -> None:
    offered = (("None", "light"), ("Office Lamp", "light"))
    assert parse_light_off_args("turn off none", offered) is None
    req = prepare_light_off_choice("turn off the office lamp", offered)
    assert req is not None
    assert dict(req.options) == {"Office Lamp": "Office Lamp"}


def test_non_light_device_matching_name_blocks_in_both_modes() -> None:
    colliding = (("Office Light", "light"), ("Office Light", "switch"))
    assert parse_light_off_args("turn off the office light", colliding) is None
    assert prepare_light_off_choice("turn off the office light", colliding) is None

    colliding_with_other = (("Office Light", "light"), ("Office Light", "switch"), ("Kitchen Lights", "light"))
    assert parse_light_off_args("turn off the office light", colliding_with_other) is None
    assert prepare_light_off_choice("turn off the office light", colliding_with_other) is None
    req = prepare_light_off_choice("turn off the kitchen lights", colliding_with_other)
    assert req is not None
    assert dict(req.options) == {"Kitchen Lights": "Kitchen Lights"}

    non_light_and_different_light = (("Office Light", "switch"), ("Office Lamp", "light"))
    assert parse_light_off_args("turn off the office light", non_light_and_different_light) is None
    assert prepare_light_off_choice("turn off the office light", non_light_and_different_light) is None
    assert prepare_light_off_choice("lights off in the office", non_light_and_different_light) is None

    room_collision = (("Den", "light"), ("Den", "media_player"))
    assert parse_light_off_args("turn off the den", room_collision) is None
    assert prepare_light_off_choice("turn off the den", room_collision) is None
    assert prepare_light_off_choice("lights off in the den", room_collision) is None


def test_appended_light_word_cannot_match_non_light_or_other_light_device() -> None:
    # ("Den", "light") + ("Den Light", "switch"): appending "light" yields "turn off the Den light".
    den_switch = (("Den", "light"), ("Den Light", "switch"))
    assert parse_light_off_args("turn off the den", den_switch) is None
    assert prepare_light_off_choice("flick off the den", den_switch) is None
    assert prepare_light_off_choice("kill the lamp in the den", den_switch) is None
    assert resolve_light_off_choice("flick off the den", den_switch, "Den") is None

    # ("Porch", "light") + ("Porch Light Socket", "switch"): constructed request words are a subset of the switch's.
    porch_socket = (("Porch", "light"), ("Porch Light Socket", "switch"))
    assert parse_light_off_args("turn off the porch", porch_socket) is None
    assert prepare_light_off_choice("flick off the porch", porch_socket) is None
    assert resolve_light_off_choice("flick off the porch", porch_socket, "Porch") is None

    # ("Kitchen", "light") + ("Kitchen Light", "light"): appending "light" would name the other light.
    two_lights = (("Kitchen", "light"), ("Kitchen Light", "light"))
    assert parse_light_off_args("turn off the kitchen", two_lights) is None
    assert resolve_light_off_choice("flick off the kitchen", two_lights, "Kitchen") is None
    # A hidden colliding light ('Kitchen') also blocks different-noun utterances ('kitchen lamp', 'kitchen spots')
    # while still allowing an exact match to the surviving light ('kitchen light').
    assert prepare_light_off_choice("kill the kitchen lamp", two_lights) is None
    assert prepare_light_off_choice("kitchen spots off", two_lights) is None
    assert resolve_light_off_choice("kill the kitchen lamp", two_lights, "Kitchen Light") is None
    assert parse_light_off_args("turn off the kitchen light", two_lights) == {
        "request": "turn off the Kitchen Light",
    }
    assert prepare_light_off_choice("turn off the kitchen light", two_lights) is not None


def test_possessive_and_plural_restricted_words_are_blocked_and_curly_apostrophe_works() -> None:
    restricted_offered = (
        ("Garage's Light", "light"),
        ("Camera's Light", "light"),
        ("Alarm's Light", "light"),
        ("Gates Light", "light"),
        ("Alarms Light", "light"),
        ("Locks Light", "light"),
        ("Office Lamp", "light"),
    )
    req = prepare_light_off_choice("lights off in the office", restricted_offered)
    assert req is not None
    assert set(req.options) == {"Office Lamp"}
    for phrase in (
        "turn off the garage's light",
        "turn off the camera's light",
        "turn off the alarm's light",
        "turn off who's lamp",
        "turn off it's",
    ):
        assert prepare_light_off_choice(phrase, restricted_offered) is None
        assert parse_light_off_args(phrase, restricted_offered) is None

    # Benign possessive light name matches with curly apostrophe (U+2019).
    mom = (("Mom's Lamp", "light"),)
    assert parse_light_off_args("turn off mom\u2019s lamp", mom) == {"request": "turn off the Mom's Lamp"}
    assert resolve_light_off_choice("kill mom\u2019s lamp", mom, "Mom's Lamp") == {"request": "turn off the Mom's Lamp"}


def test_non_light_device_target_subset_or_noun_is_refused() -> None:
    offered = (("Hall Fan", "fan"), ("Hall Lamp", "light"), ("Living Room TV", "media_player"))
    assert prepare_light_off_choice("flick off the fan", offered) is None
    assert prepare_light_off_choice("pop off the tv", offered) is None
    assert prepare_light_off_choice("flick off the hall fan", offered) is None
    # Asking for a non-light noun when no light contains that noun is refused even if not exposed.
    assert prepare_light_off_choice("flick off the bedroom fan", (("Bedroom Lamp", "light"),)) is None
    # Legitimate light request in the same room still prepares normally.
    assert prepare_light_off_choice("lights off in the hall", offered) is not None
    # A real light whose name includes "fan" is still allowed.
    fan_light = (("Fan Light", "light"), ("Hall Fan", "fan"))
    assert prepare_light_off_choice("turn off the fan light", fan_light) is not None


def test_pick_must_be_grounded_in_spoken_words() -> None:
    assert resolve_light_off_choice("flick off the heater", OFFERED, "Den Spots") is None
    assert resolve_light_off_choice("snap off the tv", OFFERED, "Den Spots") is None
    # "radiator" is not in _NON_LIGHT_NOUNS, so prepare succeeds and only the grounding check blocks it.
    assert prepare_light_off_choice("flick off the radiator", OFFERED) is not None
    assert resolve_light_off_choice("flick off the radiator", OFFERED, "Den Spots") is None
    # "kill the office lamp" contains a light noun and prepares, but shares no content word with "Kitchen Lights".
    assert prepare_light_off_choice("kill the office lamp", OFFERED) is not None
    assert resolve_light_off_choice("kill the office lamp", OFFERED, "Kitchen Lights") is None
    # Regression: all spoken non-noun content words must appear in the chosen light name.
    multi = (("Bedroom Desk Lamp", "light"), ("Bedroom Floor Lamp", "light"), ("Office Lamp", "light"))
    assert resolve_light_off_choice("kill the bedroom desk lamp", multi, "Bedroom Floor Lamp") is None
    assert resolve_light_off_choice("turn off the office printer", multi, "Office Lamp") is None


def test_blocked_subsets_and_restricted_lights_prevent_wrong_switches() -> None:
    assert prepare_light_off_choice("turn off the fan", (("Fan Light", "light"), ("Hall Fan", "fan"))) is None
    assert prepare_light_off_choice("turn off the hall", (("Hall Fan", "fan"), ("Hall Lamp", "light"))) is None
    assert prepare_light_off_choice("lights off in the front", (("Front Door Light", "light"), ("Front Porch Light", "light"))) is None
    assert resolve_light_off_choice("turn off the den", (("Den", "light"),), "Den") == {"request": "turn off the Den light"}
    assert resolve_light_off_choice("kill the office lamp", OFFERED, "Office Lamp") == {
        "request": "turn off the Office Lamp",
    }


def test_picker_instructions_refuse_timed_conditional_and_non_immediate() -> None:
    for req in (
        prepare_light_on_choice("lights on in the den", OFFERED),
        prepare_light_off_choice("lights off in the den", OFFERED),
    ):
        assert req is not None
        inst = req.instructions.lower()
        assert "immediately" in inst
        assert "timed" in inst
        assert "conditional" in inst
        assert "non-immediate" in inst
        none_desc = req.none_description.lower()
        assert "timed" in none_desc
        assert "conditional" in none_desc


@pytest.mark.parametrize(
    ("text", "turn_on"),
    [
        # ON verbs and patterns
        ("turn on the office lamp", True),
        ("switch on the office lamp", True),
        ("power on the office lamp", True),
        ("flip on the office lamp", True),
        ("flick on the office lamp", True),
        ("put on the office lamp", True),
        ("pop on the office lamp", True),
        ("snap on the office lamp", True),
        ("turn the office lamp on", True),
        ("turn on the lights in the den", True),
        ("turn the lights on in the den", True),
        ("lights on in the den", True),
        ("office lamp on", True),
        # OFF verbs and patterns
        ("turn off the office lamp", False),
        ("switch off the office lamp", False),
        ("power off the office lamp", False),
        ("flip off the office lamp", False),
        ("flick off the office lamp", False),
        ("put off the office lamp", False),
        ("pop off the office lamp", False),
        ("snap off the office lamp", False),
        ("turn the office lamp off", False),
        ("turn off the lights in the den", False),
        ("turn the lights off in the den", False),
        ("lights off in the den", False),
        ("office lamp off", False),
        ("kill the lights in the den", False),
        ("cut the lamp in the office", False),
        ("kill the office lamp", False),
        ("cut the office lamp", False),
        ("douse the office lamp", False),
        ("extinguish the office lamp", False),
    ],
)
def test_model_mode_accepts_every_pattern_and_verb(text: str, turn_on: bool) -> None:
    fn = prepare_light_on_choice if turn_on else prepare_light_off_choice
    req = fn(text, OFFERED)
    assert req is not None, text
    assert dict(req.options) == SAFE_LIGHT_OPTIONS


def test_speak_light_result_strips_prefixes_and_keeps_honest_failures() -> None:
    assert speak_light_result(SkillResult(SkillStatus.OK, value=Changed("done: Turned off the lights"))) == "Turned off the lights."
    assert speak_light_result(SkillResult(SkillStatus.OK, value=Changed("done: "))) == "Done."
    assert speak_light_result(SkillResult(SkillStatus.OK, value=Looked("done: right now the den spots are off"))) == "Right now the den spots are off."
    assert speak_light_result(SkillResult(SkillStatus.REFUSED, value=REFUSED_LOCKS, reason=str(REFUSED_LOCKS))) == "I may not control locks and covers on this turn."
    assert speak_light_result(SkillResult(SkillStatus.REFUSED, value=REFUSED_PEOPLE, reason=str(REFUSED_PEOPLE))) == "I can only do that for a household member."
    assert speak_light_result(SkillResult(SkillStatus.REFUSED, value=REFUSED_UNSCREENED, reason=str(REFUSED_UNSCREENED))) == "The list of devices isn't ready yet."
    assert speak_light_result(SkillResult(SkillStatus.FAILED, value=RESTRICTED_AFFECTED, reason=str(RESTRICTED_AFFECTED))) == "Something I'm not allowed to change may have been affected."
    miss = Untried("failed: no match", "the home didn't understand that")
    assert speak_light_result(SkillResult(SkillStatus.FAILED, value=miss, reason=str(miss))) == "The home didn't understand that."
    timeout = Unsure("error: timeout", "I didn't hear back about that")
    assert speak_light_result(SkillResult(SkillStatus.FAILED, value=timeout, reason=str(timeout))) == "I didn't hear back about that."
