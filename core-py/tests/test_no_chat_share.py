"""How much of each skill is answered with no chat-model call at all, over many ways of asking.

The corpus is the strict table of ``test_decision_first_no_chat`` plus ``MORE``: ways of asking written as a person might
say them, whether or not code reads them. A fake decision model that is always right picks the skill and the wanted
option, so the share measures what code can carry, not how good a model is. All phrases are made up.

To measure a real local decision model instead (an OpenAI-compatible endpoint), run this file as a script with
``ONMYSAYSO_LOCAL_DECISION_URL`` and ``ONMYSAYSO_LOCAL_DECISION_MODEL`` set.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_decision_first_no_chat as rig
from test_decision_first_no_chat import PHRASE_TABLE, PhraseCase, _say

_FIND = "find a recipe for pancakes"

MORE: tuple[PhraseCase, ...] = (
    _say("listening_mode", "listening_choice", "you can stop waiting for the wake word", "always", "always",
         listening="wake_word"),
    _say("time", "clock", "got the time?", "It is "),
    _say("time", "clock", "which day of the week is it", "It is "),
    _say("time", "clock", "do you know what time it is", "It is "),
    _say("time", "clock", "what's the date", "It is "),
    _say("time", "clock", "is it past noon yet", "It is "),
    _say("memory", "remember_note", "don't forget that the neighbour has our ladder", "Remembered", "the neighbour has our ladder"),
    _say("memory", "remember_note", "can you save this: the meter is under the stairs", "Remembered", "the meter is under the stairs"),
    _say("memory", "remember_note", "for the record the boiler was serviced in March", "Remembered", "the boiler was serviced in March"),
    _say("memory", "remember_note", "I want you to know the alarm code changed", "Remembered", "the alarm code changed"),
    _say("memory", "recall_note", "what did I say about the ladder", "behind the shed", "the ladder"),
    _say("memory", "recall_note", "where did I tell you the spare key was", "in the drawer", "the spare key"),
    _say("memory", "recall_note", "what did I ask you to remember", "spare key", "everything"),
    _say("forget", "forget_note", "you can forget about the dentist now", "Shall I forget", "the dentist"),
    _say("forget", "forget_note", "remove the ladder note", "Shall I forget", "ladder"),
    _say("forget", "forget_note", "the dentist thing, delete it", "Shall I forget", "the dentist"),
    _say("web_search", "web_lookup", "do a web search for cheap train tickets", "From the web", "cheap train tickets"),
    _say("web_search", "web_lookup", "check online whether the library is open", "From the web", "whether the library is open"),
    _say("web_search", "web_lookup", "have a look on the internet for a plumber nearby", "From the web", "a plumber nearby"),
    _say("web_search", "web_lookup", "who won the chess final last night", "From the web", "who won the chess final last night"),
    _say("other_devices", "home_devices", "shut the den fan off", "den fan off", "off_1"),
    _say("other_devices", "home_devices", "I'm cold, stop the fan in the den", "den fan off", "off_1"),
    _say("other_devices", "home_devices", "how hot is it in the office", "21", "state_1"),
    _say("other_devices", "home_devices", "switch off the fan", "den fan off", "off_1"),
    _say("recipe", "recipe_steps", "I fancy making pancakes, how does it go", "flour", "search"),
    _say("recipe", "recipe_steps", "what do I need for the pancakes recipe", "flour", "ingredients", before=_FIND),
    _say("recipe", "recipe_steps", "okay what's after that", "Whisk", "next", before=_FIND),
    _say("recipe", "recipe_steps", "say that step one more time", "Whisk", "repeat", before=_FIND),
    _say("socratic", "socratic", "quiz me instead of telling me", "is on", "start"),
    _say("socratic", "socratic", "just give me straight answers again", "is off", "stop"),
    _say("listening_mode", "listening_choice", "switch to push to talk", "wake word", "wake_word", listening="always"),
    _say("listening_mode", "listening_choice", "listen continuously", "always", "always", listening="wake_word"),
    _say("listening_mode", "listening_choice", "stop chiming in unless I call you", "wake word", "wake_word", listening="always"),
    _say("questions_game", "question_game", "shall we do the thing where every answer is a question", "?", "start_unknown"),
    _say("questions_game", "question_game", "challenge you to a game of questions", "?", "start_solo"),
)


def _handled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: PhraseCase) -> bool:
    spoken, hosted, local, _ = rig._run_gateway_phrase(tmp_path, monkeypatch, case)
    return not hosted.requests and not local.requests and case.expect.lower() in spoken.lower() and bool(spoken)


def measure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[int, int, list[str]]]:
    """Per ability: (handled with no chat call, asked, the phrases that were not)."""
    out: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for i, case in enumerate((*PHRASE_TABLE, *MORE)):
        (tmp_path / str(i)).mkdir()
        with monkeypatch.context() as patch:
            # every setting at its default: what a household that changed nothing gets
            out[case.ability].append((case.phrase, _handled(tmp_path / str(i), patch, replace(case, read_first=False))))
    return {a: (sum(ok for _, ok in rows), len(rows), [p for p, ok in rows if not ok]) for a, rows in out.items()}


def report(shares: dict[str, tuple[int, int, list[str]]]) -> str:
    lines = [f"{a}: {n}/{total}" + (f"  (not: {'; '.join(missed)})" if missed else "") for a, (n, total, missed) in sorted(shares.items())]
    done, total = sum(s[0] for s in shares.values()), sum(s[1] for s in shares.values())
    return "\n".join([*lines, f"all: {done}/{total} = {100 * done / total:.0f}% with no chat-model call"])


# The least each newly routed skill handles of the whole corpus above. Raise when code learns more phrasings.
FLOOR = {
    "time": 10, "memory": 8, "forget": 5, "other_devices": 8, "recipe": 7, "socratic": 6,
    "listening_mode": 5, "questions_game": 7,
}


def test_the_share_handled_without_a_chat_model_does_not_fall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shares = measure(tmp_path, monkeypatch)
    print(report(shares))
    assert {a: shares[a][0] for a, least in FLOOR.items() if shares[a][0] < least} == {}, report(shares)


if __name__ == "__main__":
    url, model = os.environ.get("ONMYSAYSO_LOCAL_DECISION_URL"), os.environ.get("ONMYSAYSO_LOCAL_DECISION_MODEL")
    if url and model:
        from onmysayso_router.route import OpenAIChoiceClient

        def _real(*_a: Any, **_kw: Any) -> OpenAIChoiceClient:
            return OpenAIChoiceClient(url, model, timeout=2.0)

        rig._RoutingFakeDecisionClient = _real  # type: ignore[assignment, misc]
    with pytest.MonkeyPatch.context() as patch, tempfile.TemporaryDirectory() as tmp:
        print(report(measure(Path(tmp), patch)))
