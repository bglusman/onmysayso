"""The candidate-value filler, and timers and weather on it, with a fake decision model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from onmysayso_tools.form import (
    Ask,
    Candidate,
    ChoiceQuestion,
    Field,
    FieldType,
    Form,
    FormContext,
    FormKey,
    FormStore,
    FormTurnCall,
    HandOn,
    HandOnCounter,
    Ready,
    duration_candidates,
    fill_form,
    name_candidates,
    number_candidates,
    time_candidates,
)
from onmysayso_tools.timer_routes import CANCEL_TIMER_ROUTE, SET_TIMER_ROUTE, parse_set_timer_args
from onmysayso_tools.weather_skill import WEATHER_SKILL
from onmysayso_tools.skill_spec import Skill


class _Model:
    """Picks the option whose label is wanted for a field; ``"*"`` takes the first, anything else is answered as is."""

    def __init__(self, **wants: str) -> None:
        self.wants = wants
        self.calls: list[dict[str, list[str]]] = []

    def choose_many(self, questions: Mapping[str, ChoiceQuestion], state: Mapping[str, Any]) -> Mapping[str, str | None]:
        self.calls.append({name: list(q.options.values()) for name, q in questions.items()})
        out: dict[str, str | None] = {}
        for name, q in questions.items():
            want = self.wants.get(name, "*")
            out[name] = next((i for i, label in q.options.items() if want in ("*", label)), want)
        return out


def _run(skill: Skill, text: str, model: _Model | None, *, store: FormStore | None = None, open_only: bool = False) -> Any:
    assert skill.form is not None and skill.form.run_turn is not None
    return skill.form.run_turn(FormTurnCall(
        text=text,
        ctx=FormContext(key=FormKey("dev", "person_a")),
        dispatch=lambda _a: pytest.fail("the host dispatches"),
        decision_client=model,
        store=store if store is not None else FormStore(),
        handons=HandOnCounter(),
        open_only=open_only,
    ))


# ------------------------------------------------------------------ what code reads out of a sentence


def test_code_reads_numbers_durations_times_and_known_names() -> None:
    said = "set 30 and twenty five for half an hour and 5 minutes at 6:30 or seven pm or noon for Robin"
    assert [c.value for c in number_candidates("set 30 and twenty five and 2.5")] == [30.0, 25.0, 2.5]
    assert [c.value for c in duration_candidates(said)] == [2100]
    assert [c.value for c in duration_candidates("an hour and a half, then 10 secs")] == [5400, 10]
    assert [c.value for c in time_candidates(said)] == ["6:30", "seven pm", "noon"]
    assert [c.value for c in name_candidates(said, ["Robin", "Rob", "Kim"])] == ["Robin"]


def test_a_clock_time_keeps_the_words_said_and_no_half_of_the_day_is_assumed() -> None:
    assert [c.value for c in time_candidates("wake me at 7:15")] == ["7:15"]


_PLAN = Form(
    name="plan",
    fields=(
        Field("low", FieldType.NUMBER, "Lowest?", candidates=number_candidates),
        Field("high", FieldType.NUMBER, "Highest?", candidates=number_candidates),
        Field("at", FieldType.TIME, "When?", candidates=time_candidates),
        Field("who", FieldType.NAME, "Who?", required=False, candidates=lambda t, _c: name_candidates(t, ["Robin"])),
    ),
)


def _fill(text: str, model: _Model) -> Any:
    return fill_form(_PLAN, text, ctx=FormContext(key=FormKey("dev", "person_a")), decision_client=model, allow_ask=False)


def test_the_model_says_which_candidate_goes_in_which_field_in_one_call() -> None:
    model = _Model(low="12", high="20")
    out = _fill("between 20 and 12 at 5 pm for Robin", model)
    assert out == Ready({"low": 12.0, "high": 20.0, "at": "5 pm", "who": "Robin"})
    assert len(model.calls) == 1 and set(model.calls[0]) == {"low", "high", "at", "who"}


@pytest.mark.parametrize("answer", ["99", "c9", "none", "", "20.0"])
def test_the_model_cannot_supply_a_value_of_its_own(answer: str) -> None:
    assert isinstance(_fill("between 12 and 20 at 5 pm", _Model(low=answer)), HandOn)


def test_an_extractor_cannot_offer_what_the_sentence_does_not_say() -> None:
    form = Form(name="n", fields=(Field("who", FieldType.NAME, "Who?", candidates=lambda _t, _c: [Candidate("Kim", "Kim")]),))
    model = _Model()
    out = fill_form(form, "say hello", ctx=FormContext(key=FormKey("d", "p")), decision_client=model, allow_ask=False)
    assert isinstance(out, HandOn) and model.calls == []


# ------------------------------------------------------------------ timers


@pytest.mark.parametrize(("text", "want"), [
    ("set a timer for half an hour and 5 minutes", {"seconds": 2100}),
    ("time five minutes", {"seconds": 300}),
    ("time me for ninety seconds", {"seconds": 90}),
    ("five minute timer please", {"seconds": 300}),
    ("a timer for 5 minutes would be great", None),  # "be great" is not known: to the chat model
    ("I need five minutes on the clock", {"seconds": 300}),
    ("can I have a timer going for an hour and a half", {"seconds": 5400}),
    ("can you kick off a countdown of twenty five minutes for me", {"seconds": 1500}),
    ("I'd like a timer for a couple of minutes", {"seconds": 120}),
    ("for the pasta I want a timer going for 10 minutes", {"seconds": 600, "label": "pasta"}),
    ("get an egg timer going for 4 minutes", {"seconds": 240, "label": "egg"}),
    ("get me another timer for 3 minutes", {"seconds": 180}),
])
def test_timer_phrasings(text: str, want: dict[str, Any] | None) -> None:
    out = _run(SET_TIMER_ROUTE, text, _Model())
    if want is None:
        assert isinstance(out, HandOn) and not out.mine
    else:
        assert out == Ready(want)


@pytest.mark.parametrize("text", [
    "set a timer for five or six minutes",
    "set a timer for a minute and a half",
    "set a timer for 5 minutes and another for 10 minutes",
    "set a 5 minute timer every day",
    "don't set a timer for 5 minutes",
    "did you set a timer for 5 minutes",
    "add 5 minutes to the timer",
    "give me another five minutes on the timer",
    "give me five minutes and turn off the lamp",
    "set a timer for 5 minutes tomorrow",
    "set a timer for 5 minutes at 6 pm",
    "two minutes on the clock",
    "give me a second on the clock",
    "give me five minutes",
    "is there a timer for 5 minutes?",
    "set a timer for the kitchen for 5 minutes",
])
def test_timer_never_acts_on_part_of_a_sentence(text: str) -> None:
    model = _Model()
    assert isinstance(_run(SET_TIMER_ROUTE, text, model), HandOn)
    assert model.calls == []


@pytest.mark.parametrize("wants", [{"seconds": "none"}, {"label": "none"}])
def test_timer_does_nothing_when_the_model_does_not_place_what_was_said(wants: dict[str, str]) -> None:
    store = FormStore()
    out = _run(SET_TIMER_ROUTE, "for the pasta I want a timer going for 10 minutes", _Model(**wants), store=store)
    assert isinstance(out, HandOn)
    assert store.peek(FormKey("dev", "person_a")) is None


def test_timer_without_a_length_asks_and_the_answer_finishes_it() -> None:
    store = FormStore()
    asked = _run(SET_TIMER_ROUTE, "set a pasta timer", _Model(), store=store)
    assert isinstance(asked, Ask) and asked.question == "How long should I set the timer for?"
    assert _run(SET_TIMER_ROUTE, "turn on the light", None, store=store, open_only=True) is None
    out = _run(SET_TIMER_ROUTE, "for half an hour and 5 minutes please", None, store=store, open_only=True)
    assert out == Ready({"label": "pasta", "seconds": 2100})
    assert store.peek(FormKey("dev", "person_a")) is None
    full = SET_TIMER_ROUTE.form.is_full_request  # type: ignore[union-attr,misc]
    assert full is not None and not full("half an hour please") and full("what is the weather")


@pytest.mark.parametrize(("text", "label"), [
    ("could you get rid of that timer for the pasta", "pasta"),
    ("please scrap the countdown called egg", "egg"),
    ("kill the ten minute countdown", "10 minutes"),
])
def test_cancel_phrasings_name_one_timer(text: str, label: str) -> None:
    assert _run(CANCEL_TIMER_ROUTE, text, _Model()) == Ready({"label": label})


@pytest.mark.parametrize("text", [
    "cancel the timer",
    "could you get rid of the timer",
    "don't get rid of that timer for the pasta",
    "get rid of all timers except the one for pasta",
    "get rid of the timer for the pasta and the lamp",
])
def test_cancel_never_falls_back_to_every_timer(text: str) -> None:
    assert isinstance(_run(CANCEL_TIMER_ROUTE, text, _Model()), HandOn)


def test_cancel_does_nothing_when_the_model_names_none() -> None:
    assert isinstance(_run(CANCEL_TIMER_ROUTE, "could you get rid of that timer for the pasta", _Model(label="none")), HandOn)


# ------------------------------------------------------------------ weather


@pytest.mark.parametrize(("text", "want"), [
    ("tell me about Friday's rain in Seattle", {"day": "friday", "place": "Seattle", "question": "rain"}),
    ("tomorrow are we going to see any snow", {"day": "tomorrow", "question": "snow"}),
    ("Saturday what's the weather looking like for Leeds", {"day": "saturday", "place": "Leeds"}),
    ("tonight let me know the forecast we are expecting in New York", {"day": "tonight", "place": "New York"}),
    ("are we expecting frost overnight", {"day": "tonight", "question": "freeze"}),
    ("how windy is the weekend going to be", {"day": "weekend", "question": "how_windy"}),
    ("will we need an umbrella in Boston on Monday", {"day": "monday", "place": "Boston", "question": "umbrella"}),
    ("let me know how cold it will be tomorrow", {"day": "tomorrow"}),
])
def test_weather_phrasings(text: str, want: dict[str, str]) -> None:
    assert _run(WEATHER_SKILL, text, _Model()) == Ready(want)


@pytest.mark.parametrize("text", [
    "tell me about the weather next week",
    "tell me about rain or snow tomorrow",
    "tell me about the weather today and tomorrow",
    "tell me about the weather in the garage",
    "tell me about the weather in Boston on the 5th",
    "tell me the weather at home in Boston",
    "tell me Seattle's rain tomorrow",
    "turn off the sprinkler if it will rain",
    "tell me about my day",
])
def test_weather_never_answers_for_part_of_a_sentence(text: str) -> None:
    model = _Model()
    assert isinstance(_run(WEATHER_SKILL, text, model), HandOn)
    assert model.calls == []


@pytest.mark.parametrize("wants", [{"place": "none"}, {"question": "none"}, {"place": "Seattle"}])
def test_weather_does_nothing_when_the_model_does_not_place_what_was_said(wants: dict[str, str]) -> None:
    assert isinstance(_run(WEATHER_SKILL, "tell me about Friday's rain in Seattle", _Model(**wants)), HandOn)


def test_weather_without_a_model_never_answers_for_home_when_a_place_was_said() -> None:
    assert isinstance(_run(WEATHER_SKILL, "tell me about Friday's rain in Seattle", None), HandOn)


def test_the_model_picks_between_two_places_only_if_the_other_words_are_known() -> None:
    out = _run(WEATHER_SKILL, "any rain in Leeds for Mum tomorrow", _Model(place="in Leeds"))
    assert isinstance(out, HandOn)


def test_a_named_day_is_never_taken_for_a_place() -> None:
    model = _Model(place="in Christmas")
    assert isinstance(_run(WEATHER_SKILL, "tell me about any rain for Christmas", model), HandOn)
    assert model.calls[0]["place"] == ["in Christmas"]


def test_code_reads_a_half_hour_and_minutes_without_a_model() -> None:
    assert parse_set_timer_args("set a timer for half an hour and 5 minutes") == {"seconds": 2100}


# ------------------------------------------------------------------ statements, questions and answers


@pytest.mark.parametrize("text", [
    "will the pasta timer end now",
    "will the pasta timer end now?",
    "would the pasta timer turn off?",
    "will the ten minute timer stop?",
    "can the pasta timer stop now?",
    "the pasta timer will end now",
    "you will end the pasta timer",
    "that timer for the pasta will end right now",
    "turn the timer off for 5 minutes",
    "i cancel the pasta timer",
    "could the egg timer be off",
])
def test_a_statement_or_question_never_cancels_a_timer(text: str) -> None:
    model = _Model()
    assert isinstance(_run(CANCEL_TIMER_ROUTE, text, model), HandOn)
    assert model.calls == []


@pytest.mark.parametrize("text", [
    "turn the pasta timer off",
    "can you please get rid of the pasta timer right now",
])
def test_a_request_that_opens_with_the_verb_cancels(text: str) -> None:
    assert _run(CANCEL_TIMER_ROUTE, text, _Model()) == Ready({"label": "pasta"})


@pytest.mark.parametrize("text", [
    "i have a timer going for 10 minutes",
    "we have 10 minutes on the clock",
    "i have a ten minute timer going",
    "we need a second on the clock",
    "will the ten minute timer start",
    "will the 10 minute timer go off",
    "have you set a 10 minute timer",
    "did you set a timer",
    "you have 5 minutes on the clock",
    "we have a timer",
    "i like the timer",
    "time to get going",
    "the 10 minute timer has to start",
    "set a timer to kick off the pasta for 10 minutes",
    "set an egg timer for 10 minutes for the pasta",
    "you set a timer",
    "you want a 10 minute timer",
])
def test_a_statement_or_question_never_sets_a_timer(text: str) -> None:
    store = FormStore()
    assert isinstance(_run(SET_TIMER_ROUTE, text, _Model(), store=store), HandOn)
    assert store.peek(FormKey("dev", "person_a")) is None


@pytest.mark.parametrize(("text", "want"), [
    ("let me have a timer for 10 minutes for the pasta", {"seconds": 600, "label": "pasta"}),
    ("set a timer for ten minutes please thank you", {"seconds": 600}),
    ("set a timer for 10 minutes for the pasta egg", {"seconds": 600, "label": "pasta egg"}),
])
def test_requests_still_set_a_timer(text: str, want: dict[str, Any]) -> None:
    assert _run(SET_TIMER_ROUTE, text, _Model()) == Ready(want)


def _asked() -> FormStore:
    store = FormStore()
    assert isinstance(_run(SET_TIMER_ROUTE, "set a timer", _Model(), store=store), Ask)
    return store


@pytest.mark.parametrize(("answer", "want"), [
    ("ten minutes", {"seconds": 600}),
    ("um, 10 minutes", {"seconds": 600}),
    ("10 minutes, thanks", {"seconds": 600}),
    ("10 minutes thanks", {"seconds": 600}),
    ("10 minutes thank you", {"seconds": 600}),
    ("uh ten minutes", {"seconds": 600}),
    ("ten minutes for the pasta", {"seconds": 600, "label": "pasta"}),
])
def test_an_answer_to_how_long_is_taken(answer: str, want: dict[str, Any]) -> None:
    full = SET_TIMER_ROUTE.form.is_full_request  # type: ignore[union-attr,misc]
    assert full is not None and not full(answer)
    assert _run(SET_TIMER_ROUTE, answer, None, store=_asked(), open_only=True) == Ready(want)


@pytest.mark.parametrize("unit", ["minutes", "five minutes"])
def test_a_number_without_a_unit_is_asked_about_and_never_assumed(unit: str) -> None:
    store = _asked()
    again = _run(SET_TIMER_ROUTE, "five", None, store=store, open_only=True)
    assert isinstance(again, Ask) and again.question == "Is that five seconds, minutes or hours?"
    full = SET_TIMER_ROUTE.form.is_full_request  # type: ignore[union-attr,misc]
    assert full is not None and not full(unit)
    assert _run(SET_TIMER_ROUTE, unit, None, store=store, open_only=True) == Ready({"seconds": 300})


@pytest.mark.parametrize("text", [
    "take the umbrella",
    "bring in my boots",
    "put on some rain",
    "can you put on rain",
    "take my coat for me",
    "look out for snow",
    "we know it's going to rain",
    "i love the rain",
    "wear a coat",
    "get my boots",
    "is it going to be cold in May",
    "how warm is it in the bath",
])
def test_a_command_or_statement_is_not_a_forecast_request(text: str) -> None:
    model = _Model()
    assert isinstance(_run(WEATHER_SKILL, text, model), HandOn)
    assert model.calls == []


@pytest.mark.parametrize(("skill", "text"), [
    (SET_TIMER_ROUTE, "set a timer for 5 minutes"),
    (CANCEL_TIMER_ROUTE, "cancel the pasta timer"),
    (WEATHER_SKILL, "what's the weather like tomorrow"),
])
def test_a_request_code_reads_whole_ends_an_open_question(skill: Skill, text: str) -> None:
    store = _asked()
    assert isinstance(_run(skill, text, None, store=store), Ready)
    assert store.peek(FormKey("dev", "person_a")) is None


def test_an_answer_naming_another_timer_is_not_taken() -> None:
    store = FormStore()
    assert isinstance(_run(SET_TIMER_ROUTE, "set a pasta timer", _Model(), store=store), Ask)
    assert _run(SET_TIMER_ROUTE, "ten minutes for the egg", None, store=store, open_only=True) is None


@pytest.mark.parametrize("said", [
    "one sec",
    "just a second",
    "just a minute",
    "ok one minute",
    "hang on a moment",
    "give me a minute please",
])
def test_asking_to_wait_is_not_a_length_and_keeps_the_question(said: str) -> None:
    store = _asked()
    before = store.peek(FormKey("dev", "person_a"))
    full = SET_TIMER_ROUTE.form.is_full_request  # type: ignore[union-attr,misc]
    assert full is not None and not full(said)
    out = _run(SET_TIMER_ROUTE, said, None, store=store, open_only=True)
    assert isinstance(out, Ask) and out.question == "Okay."
    assert store.peek(FormKey("dev", "person_a")) is not before
    assert _run(SET_TIMER_ROUTE, "ten minutes", None, store=store, open_only=True) == Ready({"seconds": 600})


@pytest.mark.parametrize("said", ["one minute", "a minute", "for one minute"])
def test_a_bare_minute_is_still_an_answer(said: str) -> None:
    assert _run(SET_TIMER_ROUTE, said, None, store=_asked(), open_only=True) == Ready({"seconds": 60})


@pytest.mark.parametrize("text", ["five minute timer going off", "ten minute timer up", "timer going off"])
def test_a_ringing_timer_does_not_set_another(text: str) -> None:
    store = FormStore()
    model = _Model()
    assert isinstance(_run(SET_TIMER_ROUTE, text, model, store=store), HandOn)
    assert model.calls == [] and store.peek(FormKey("dev", "person_a")) is None


@pytest.mark.parametrize("text", [
    "what's the weather like there",
    "what's the weather there tomorrow",
    "is it going to be cold there",
    "will we need a coat there",
])
def test_there_is_never_answered_for_home(text: str) -> None:
    model = _Model()
    assert isinstance(_run(WEATHER_SKILL, text, model), HandOn)
    assert model.calls == []


@pytest.mark.parametrize("text", ["tomorrow is there going to be any snow", "tomorrow are there going to be any snow", "is it true there's going to be any snow tomorrow"])
def test_there_in_is_there_is_not_a_place(text: str) -> None:
    want = None if "true" in text else Ready({"day": "tomorrow", "question": "snow"})
    out = _run(WEATHER_SKILL, text, _Model())
    assert out == want if want else isinstance(out, HandOn)


def test_there_is_not_a_place() -> None:
    assert _run(WEATHER_SKILL, "is it looking like there's any snow tomorrow", _Model()) == Ready({"day": "tomorrow", "question": "snow"})
