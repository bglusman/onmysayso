"""The routes for the clock, memory, web search, other devices, recipes, listening, learning and the spoken game: what
code offers the decision model, and that rights, privacy and refusals are as before."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_tools.builtin_routes import load_builtin_routes
from onmysayso_tools.skill_spec import SkillRegistry, safe_prepare_choice, safe_read_args
from onmysayso_tools.spoken_routes import CLOCK_SKILL, make_devices_skill, make_web_skill
from onmysayso_tools.trims import candidates

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_decision_first_no_chat as rig
from household.authority import offered_tools, permitted_skills
from household.policy import decide_turn

GROUPS = ("clock", "memory", "web", "devices", "recipes", "listening", "learning", "game")
SKILLS = load_builtin_routes(GROUPS)
BY_NAME = {s.name: s for s in SKILLS} | {"web_lookup": make_web_skill(read_first_result=True)}


def _permitted(**turn: Any) -> set[str]:
    decision = decide_turn(**{"ceiling": "adult", "user": "Alice", "mode": "normal", "guest_hint": False, **turn})
    return {s.name for s in permitted_skills(SkillRegistry(SKILLS), decision=decision)}


def test_who_the_new_routes_are_offered_to() -> None:
    assert _permitted() == set(BY_NAME)
    assert _permitted(mode="private") == set(BY_NAME) - {"web_lookup", "recipe_steps", "question_game"}
    assert _permitted(ceiling="guest", user=None, guest_hint=True) == {"clock", "web_lookup", "recipe_steps", "home_devices"}
    assert not _permitted(ceiling="child", user="Kit") & {"web_lookup", "recipe_steps", "listening_choice"}


def test_learning_mode_is_never_a_tool_of_the_chat_model() -> None:
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    names = {t.name for t in offered_tools(decision=decision, skills=SkillRegistry(SKILLS))}
    assert not names & set(BY_NAME)


def _options(skill: str, text: str, offered: tuple[tuple[str, str], ...] = ()) -> dict[str, str]:
    request = safe_prepare_choice(BY_NAME[skill], text, offered=offered)
    return {} if request is None else dict(request.options)


@pytest.mark.parametrize("text", [
    "hey say so, remember that Sam's charger is in the car please",
    "could you make a note that the neighbour’s cat is shy",
    "the fuse box is in the hall, remember that",
])
def test_every_offered_text_is_a_slice_of_what_was_said(text: str) -> None:
    offered = _options("remember_note", text)
    assert offered
    for says in offered.values():
        assert says.split('"', 1)[1].rstrip('"') in text.replace("’", "'")


def test_the_picked_version_is_the_one_that_is_used() -> None:
    said = "forget about the bins going out tonight"
    choice = BY_NAME["forget_note"].choice
    assert choice is not None
    assert choice.resolve(said, (), "t1") == {"what": "the bins going out tonight"}
    assert choice.resolve(said, (), "t2") == {"what": "the bins going out"}
    assert choice.resolve(said, (), "t3") is None


def test_a_trailing_time_is_offered_both_ways_and_a_negation_is_never_cut() -> None:
    texts = candidates("remember we do not water the fern tomorrow", re.compile("remember "))
    assert texts == ("we do not water the fern tomorrow", "we do not water the fern")


@pytest.mark.parametrize("skill, text", [
    ("remember_note", "do you remember that film"),
    ("remember_note", "what a lovely morning"),
    ("forget_note", "forget it"),
    ("forget_note", "cancel the pasta timer"),
    ("recall_note", "what is the capital of France"),
    ("recall_note", "what did I say about the ladder"),
    ("recall_note", "where did I tell you the spare key was"),
    ("recall_note", "do you remember where the ladder is"),
    ("recall_note", "what did I say about the note from school"),
    ("web_lookup", "what is the capital of France"),
    ("web_lookup", "find my reading glasses"),
    ("recipe_steps", "next"),
    ("recipe_steps", "how do I make my dad's diet"),
    ("listening_choice", "what is the weather"),
    ("socratic", "turn off the lights"),
    ("question_game", "what time is it"),
])
def test_nothing_is_offered_when_the_words_do_not_ask_for_it(skill: str, text: str) -> None:
    assert _options(skill, text) == {}


@pytest.mark.parametrize("text", [
    "what time is my dentist appointment", "what time is it in Tokyo", "how long until the day is over",
    "what was the date yesterday", "set a timer for the time it takes",
])
def test_the_clock_leaves_other_questions_alone(text: str) -> None:
    assert safe_read_args(CLOCK_SKILL, text) is None


HOME = (("den fan", "fan"), ("front door", "__blocked__"), ("porch lock", "lock"), ("hall plug", "switch"), ("desk lamp", "light"))


def test_devices_offers_no_switching_for_locks_lights_refusals_or_later() -> None:
    assert set(_options("home_devices", "the den fan please", HOME)) == {"on_1", "off_1", "state_1"}
    assert set(_options("home_devices", "open the porch lock", HOME)) == {"state_1"}
    for text in ("don't turn off the den fan", "turn off the den fan in ten minutes", "turn off the den fan after dinner"):
        assert set(_options("home_devices", text, HOME)) <= {"state_1"}, text
    assert _options("home_devices", "the front door", HOME) == {}
    assert _options("home_devices", "the desk lamp", HOME) == {}


def test_without_leave_to_send_names_only_a_name_said_in_full_is_offered() -> None:
    exact = make_devices_skill(send_targets=False)
    assert safe_prepare_choice(exact, "stop the fan", offered=HOME) is None
    assert safe_prepare_choice(exact, "stop the den fan", offered=HOME) is not None


def _turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: rig.PhraseCase):  # type: ignore[no-untyped-def]
    return rig._run_gateway_phrase(tmp_path, monkeypatch, case)


@pytest.mark.parametrize("skill, phrase, pick", [
    ("home_devices", "don't turn off the den fan", "off_1"),
    ("web_lookup", "what is the capital of France", "the capital of France"),
    ("remember_note", "remember that the gate is stiff", "the gate is broken"),  # a text code never offered
])
def test_a_wrong_or_invented_pick_goes_to_the_chat_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skill: str, phrase: str, pick: str,
) -> None:
    spoken, hosted, local, _ = _turn(tmp_path, monkeypatch, rig._say("memory", skill, phrase, "", pick))
    assert hosted.requests or local.requests
    assert "Remembered" not in spoken


def test_a_yes_after_a_routed_forget_forgets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ask = "forget what I told you about the dentist"

    class _AsksThenYes(rig._RoutingFakeDecisionClient):
        def __init__(self, skill: str, *, expected_phrase: str, pick: str = "") -> None:
            super().__init__(skill, expected_phrase=ask, pick="the dentist")

    monkeypatch.setattr(rig, "_RoutingFakeDecisionClient", _AsksThenYes)
    spoken, hosted, local, _ = _turn(tmp_path, monkeypatch, rig._say("forget", "forget_note", "yes", "", before=ask))
    assert "forgotten" in spoken
    assert not hosted.requests and not local.requests


def test_the_new_routes_make_no_overlap_group_with_any_other() -> None:
    from household.skill_offers import build_clash_groups
    from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES

    assert build_clash_groups(load_builtin_routes(BUILTIN_ROUTE_NAMES)) == ()


def test_starting_learning_mode_leaves_a_paused_game_alone() -> None:
    from types import SimpleNamespace

    from onmysayso_tools.spoken_routes import LEARNING_SKILL

    done: list[object] = []
    game = SimpleNamespace(paused=lambda: True, run=lambda args: done.append(args))
    session = SimpleNamespace(turn=lambda **kw: done.append(kw))
    assert LEARNING_SKILL.run is not None
    LEARNING_SKILL.run({"mode": "start"}, SimpleNamespace(assistant=SimpleNamespace(socratic=session, questions=game)))  # type: ignore[arg-type]
    assert done == [{"on": True}]

def test_a_web_search_is_the_chat_models_unless_the_household_chose_the_readout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from onmysayso_tools.skill_spec import SkillLlm

    default = load_builtin_routes(("web",))[0]
    assert default.llm is SkillLlm.ALWAYS and default.choice is None
    case = rig._say("web_search", "web_lookup", "search the web for giraffes", "", "giraffes")
    spoken, hosted, local, _ = _turn(tmp_path, monkeypatch, case)
    assert hosted.requests or local.requests
    assert "From the web" not in spoken


@pytest.mark.parametrize("topic", ["the passport", "the car"])  # no note at all, and only something said in passing
def test_recall_with_no_saved_note_goes_to_the_chat_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, topic: str,
) -> None:
    case = rig._say("memory", "recall_note", f"find my note about {topic}", "", topic)
    spoken, hosted, local, _ = _turn(tmp_path, monkeypatch, case)
    assert hosted.requests or local.requests, spoken
    assert "saved" not in spoken, spoken


@pytest.mark.parametrize("skill, text", [
    ("home_devices", "why did you turn off the den fan"),
    ("home_devices", "did you turn off the den fan"),
    ("home_devices", "I didn't turn off the den fan"),
    ("home_devices", "you shouldn't turn off the den fan"),
    ("home_devices", "no need to turn off the den fan"),
    ("home_devices", "stop turning off the den fan"),
    ("home_devices", "I can't turn off the den fan"),
    ("socratic", "I think we're done here"),
    ("socratic", "don't start learning mode"),
    ("socratic", "why did you start learning mode"),
    ("listening_choice", "I can't hear you"),
    ("listening_choice", "don't answer everything I say"),
    ("listening_choice", "did you stop listening"),
    ("question_game", "I don't want to play"),
    ("question_game", "why did you start a game"),
    ("remember_note", "remember when we went to Spain?"),
    ("remember_note", "remember that it is on the top shelf"),
    ("remember_note", "don't forget to turn off the stove"),
    ("remember_note", "remember that my sister is allergic to nuts"),
    ("remember_note", "remember that the plumber comes tomorrow"),
    ("remember_note", "no need to remember that the gate is stiff"),
    ("remember_note", "I didn't ask you, the gate is stiff, remember that"),
])
def test_words_about_something_are_not_acted_on(skill: str, text: str) -> None:
    assert _options(skill, text, HOME) == {}


@pytest.mark.parametrize("skill, text", [
    ("home_devices", "can you turn off the den fan"),
    ("home_devices", "stop the den fan"),
    ("socratic", "stop learning mode"),
    ("remember_note", "don't forget the bins go out on Tuesday"),
])
def test_plain_requests_are_still_offered(skill: str, text: str) -> None:
    assert _options(skill, text, HOME)


@pytest.mark.parametrize("phrase, pick, listening", [
    ("what ingredients are in a bloody mary", "ingredients", ""),  # no recipe in progress
    ("please respond to everything you hear from now on", "always", ""),  # a room speaker: nothing reported, nothing to change
])
def test_a_route_that_cannot_help_hands_the_turn_to_the_chat_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phrase: str, pick: str, listening: str,
) -> None:
    ability, skill = ("recipe", "recipe_steps") if not pick.startswith("wake") else ("listening_mode", "listening_choice")
    spoken, hosted, local, _ = _turn(tmp_path, monkeypatch, rig._say(ability, skill, phrase, "", pick, listening=listening))
    assert hosted.requests or local.requests, spoken


def test_recipe_steps_and_listening_hand_back_rather_than_guess() -> None:
    from types import SimpleNamespace

    from onmysayso_tools.recipe_steps import RecipeCursors, RecipeKey
    from onmysayso_tools.spoken_routes import LISTENING_SKILL, RECIPE_SKILL

    cursors, key = RecipeCursors(), RecipeKey("d", "a", "adult")
    called: list[object] = []

    def call(args: dict[str, Any]) -> str:
        called.append(args)
        return "Step 4 of 9: pour."

    assert RECIPE_SKILL.through is not None and RECIPE_SKILL.hands_back is not None
    for followed in (False, True):
        cursors.put(key, "1", "pancakes", 3)
        if not followed:
            cursors.stale(key)  # another turn came between
        cursors.new_turn(key, keep=False)
        ctx = SimpleNamespace(assistant=SimpleNamespace(recipe_cursors=cursors, recipe_key=key))
        result = RECIPE_SKILL.through({"kind": "next"}, ctx, call)  # type: ignore[arg-type]
        assert RECIPE_SKILL.hands_back(result, {}) is not followed
    assert len(called) == 1  # a stale place moves nothing
    speaker = SimpleNamespace(assistant=SimpleNamespace(listening=None, fixed_listening=True))
    assert LISTENING_SKILL.through is not None and LISTENING_SKILL.hands_back is not None
    assert LISTENING_SKILL.hands_back(LISTENING_SKILL.through({"mode": "always"}, speaker, call), {})  # type: ignore[arg-type]
    assert len(called) == 1


def test_recipes_are_not_offered_without_a_recipe_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = rig.parse_config
    monkeypatch.setattr(rig, "parse_config", lambda raw: real({k: v for k, v in raw.items() if k != "recipes"}))
    case = rig._say("recipe", "recipe_steps", "how do I make pancakes", "", "search")
    spoken, hosted, local, decisions = _turn(tmp_path, monkeypatch, case)
    assert hosted.requests or local.requests, spoken
