"""``listening_directive`` maps plain spoken commands to a mode, and leaves everything else to the model."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from household.listening import LISTENING_SCHEMA, ListeningRequest, listening_directive, spoken_result


@pytest.mark.parametrize("text,mode", [
    ("disable wake word", "always"),
    ("Disable weak word.", "always"),
    ("Librarian, please turn off the wake word", "always"),
    ("can you turn the wake word off", "always"),
    ("always listen", "always"),
    ("Enable wake word.", "wake_word"),
    ("turn on wake word mode", "wake_word"),
    ("Could you switch on the wake word?", "wake_word"),
    ("set listening mode to wake word", "wake_word"),
    ("only answer when I say Librarian", "wake_word"),
    ("disable wake word please", "always"),
    ("always listen for this call", "always"),
    ("enable the wake word now, thanks", "wake_word"),
])
def test_plain_commands_map_to_the_mode_they_ask_for(text: str, mode: str) -> None:
    assert listening_directive(text) == mode


@pytest.mark.parametrize("text", [
    "what is the wake word", "how do I disable the wake word on my phone", "tell me about wake word detection",
    "turn on the office light", "disable the alarm", "",
    # a command-like start followed by more words is an ordinary sentence, not a command
    "always listen to your mother", "listen to everything she says", "always listening devices creep me out",
    "can you disable the wake word on my phone", "drop the wake word? no, don't", "use wake word detection how does that work",
    "disable wake word and turn off the lights", "always listennow", "disable wake wordplease",
])
def test_questions_and_other_requests_are_left_to_the_model(text: str) -> None:
    assert listening_directive(text) is None


def test_the_request_logs_requested_and_reported_mode_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="household.listening")
    req = ListeningRequest(current="wake_word")
    assert req.run({"mode": "always"}).startswith("ok")
    assert req.run({"mode": "wake_word"}).startswith("no change")
    assert [r.getMessage() for r in caplog.records] == [
        "listening request requested=always reported=wake_word",
        "listening request requested=wake_word reported=wake_word"]


def test_nothing_said_about_the_wake_word_names_one() -> None:
    """The phrase is the voice agent's setting (``wake_phrases``) and the core is not told it: naming one may be wrong."""
    from types import SimpleNamespace

    from onmysayso_tools.agent import Agent

    said = [spoken_result(mode, ListeningRequest(current=now).run({"mode": mode}))
            for mode in ("wake_word", "always") for now in (None, "wake_word", "always")]
    said += [ListeningRequest().run({"mode": "wake_word"}), str(LISTENING_SCHEMA)]
    for mode in ("wake_word", "always"):
        said += Agent(None, None, None, SimpleNamespace(listening_mode=mode))._voice_lines()  # type: ignore[arg-type]
    assert [s for s in said if "librarian" in s.lower()] == []


@pytest.mark.parametrize("text", ["only answer when I say the wake word", "only listen when I say your name", "respond only when I start with the wake phrase"])
def test_asking_for_the_wake_word_need_not_name_it(text: str) -> None:
    assert listening_directive(text) == "wake_word"
