"""Socratic controls are explicit, optional, and do not confuse a question about the method with activation."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.questions import Questions, RoomQuestions
from household.socratic import directive
from household.skills import skill_listing


def test_socratic_mode_commands_and_topic_launches():
    assert directive("Start Socratic mode").action == "start"
    assert directive("Start learning mode").action == "start"
    assert not directive("Start Socratic mode").has_topic
    assert directive("Teach me about gravity Socratically").has_topic
    assert directive("Let's explore volcanoes with Socratic questions").has_topic
    assert directive("Switch off Socratic dialogue").action == "stop"
    assert directive("Please stop Socratic mode").action == "stop"
    assert directive("Let's stop Socratic dialogue please").action == "stop"
    assert directive("Stop learning mode").action == "stop"
    assert directive("Back to normal mode").action == "stop"
    for phrase in ("Could you please stop learning mode", "Can you please stop Socratic mode",
                   "Would you please turn off learning mode", "Please can you stop Socratic mode",
                   "Exit learning mode", "Let's stop learning mode", "Stop the learning mode",
                   "Go back to normal mode", "Return to normal mode"):
        assert directive(phrase).action == "stop"
    assert not directive("Let's try Socratic mode").has_topic
    assert not directive("Start Socratic dialogue please").has_topic


def test_discussing_the_method_does_not_activate_it():
    assert directive("What is the Socratic method?") is None
    assert directive("Teach me about the Socratic method") is None
    assert directive("Discuss Socratic irony") is None
    assert directive("Was Socrates a teacher?") is None
    assert directive("Set a timer for five minutes") is None
    assert skill_listing("Tell me about Socratic dialogue", [], socratic_available=True) is None


def test_natural_trailing_words_do_not_trap_the_user_in_the_mode():
    for phrase in ("Stop learning mode now", "Turn off learning mode, thank you", "Stop Socratic questions"):
        assert directive(phrase).action == "stop"
    for phrase in ("Enable learning mode", "Let's start learning mode"):
        assert directive(phrase).action == "start"
    assert directive("Stop learning mode and tell me the weather") is None  # a compound request is not a control


def test_skill_listing_has_no_leading_space_without_tools():
    assert skill_listing("What can you do", [], socratic_available=True).startswith("Socratic")
    assert skill_listing("What can you do", []) == "I have no tools available on this turn."


def test_explicit_learning_controls_take_precedence_over_games():
    from types import SimpleNamespace

    from household.brain import HouseholdAgent, _TurnLog
    from household.llm import CancelHandle
    from household.memory_view import NoMemoryView
    from household.policy import decide_turn
    from household.socratic import SocraticSession

    class Game:
        def __init__(self):
            self.stopped = False

        def active(self):
            return not self.stopped

        def heard(self, text):
            pass

        def run(self, args):
            assert args == {"action": "stop"}
            self.stopped = True
            return "Game stopped."

        def command(self, *args, **kwargs):
            raise AssertionError("Learning controls must not be routed to the game")

    game = Game()
    session = SocraticSession()
    agent = HouseholdAgent(hosted=None, local=None, memory=NoMemoryView(), user="Alice",
                           assistant=SimpleNamespace(questions=game, socratic=session), guest=False,
                           local_is_private=False)
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn = _TurnLog()
    result = list(agent.run_turn("Start learning mode", decision=decision, turn_id="1",
                                 turn_log=turn, cancel=CancelHandle()))
    assert result == ["Socratic dialogue is on. What would you like to explore?"]
    assert game.stopped and turn.socratic_action == "start"
    session.active = True
    turn = _TurnLog()
    result = list(agent.run_turn("Stop learning mode", decision=decision, turn_id="2",
                                 turn_log=turn, cancel=CancelHandle()))
    assert result == ["Socratic dialogue is off."] and turn.socratic_action == "stop"


@pytest.mark.parametrize("bare_stop, said", [("end", "Game stopped."), ("pause", "Paused.")])
def test_bare_stop_is_for_the_game_or_for_learning(bare_stop, said):
    from types import SimpleNamespace

    from household.brain import HouseholdAgent, _TurnLog
    from household.llm import CancelHandle
    from household.memory_view import NoMemoryView
    from household.policy import decide_turn
    from household.socratic import SocraticSession

    game = RoomQuestions(Questions(bare_stop=bare_stop), "g", "r", "p")
    game.command("Start solo game of questions now")
    agent = HouseholdAgent(hosted=None, local=None, memory=NoMemoryView(), user="Alice",
                           assistant=SimpleNamespace(questions=game, socratic=SocraticSession()), guest=False,
                           local_is_private=False)
    decision = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    assert list(agent.run_turn("Stop", decision=decision, turn_id="1", turn_log=_TurnLog(),
                               cancel=CancelHandle())) == [said]
    agent.assistant.socratic.active = True
    turn = _TurnLog()
    assert list(agent.run_turn("Stop", decision=decision, turn_id="2", turn_log=turn,
                               cancel=CancelHandle())) == ["Socratic dialogue is off."]
    assert turn.socratic_action == "stop"
