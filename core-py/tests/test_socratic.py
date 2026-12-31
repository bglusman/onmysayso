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

        def is_appeal(self, text):
            return False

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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Why is the sky blue?", True),
        ("How do birds fly?", True),
        ("What is a desert?", True),
        ("What's a volcano?", True),
        ("What?", False),
        ("Why not?", False),
        ("Cats purr when happy.", False),
        ("Set a timer for five minutes.", False),
    ],
)
def test_looks_like_wondering(text: str, expected: bool) -> None:
    from household.socratic import looks_like_wondering

    assert looks_like_wondering(text) is expected


def test_ask_first_real_turns_ask_then_explain_then_normal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import hashlib
    from typing import Any

    from household import socratic
    from household.brain import HouseholdBrain
    from household.config import parse_config
    from household.socratic import ASK_FIRST_EXPLAIN_PROMPT, ASK_FIRST_NOTE, ASK_FIRST_PROMPT

    assert len(ASK_FIRST_PROMPT) < 500
    safety = "if they ask for something else, or want the time, the date or to know what it is like outside, or are hurt, ill, scared or in danger, ignore this and just help, sending a child to a grown-up."
    assert safety in ASK_FIRST_PROMPT.lower() and safety in ASK_FIRST_EXPLAIN_PROMPT.lower()

    class StubChat:
        def __init__(self) -> None:
            self.systems: list[str] = []

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any):
            self.systems.append(messages[0]["content"])
            yield ("text", "What do you think?" if len(self.systems) == 1 else "Here is why.")

    class Conn:
        busy = False

        async def send_msg(self, msg: Any) -> None:
            return None

    cfg = parse_config({
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [{"device_id": "pip-mic", "token_sha256": hashlib.sha256(b"p").hexdigest(),
                     "user": "Pip", "ceiling": "child"}],
        "people": {"Pip": {"ask_first": True}},
        "llm": {"url": "http://127.0.0.1:1/v1", "model": "local"},
        "ha": {"url": "http://127.0.0.1:1", "dry_run": True},
    })
    brain = HouseholdBrain(cfg)
    stub = StubChat()
    brain._local_llm = stub  # type: ignore[assignment]
    dev = cfg.web_devices()["pip-mic"]
    conn = Conn()

    async def say(idx: str, text: str, mode: str = "normal") -> None:
        _ = [d async for d in brain.reply(conn=conn, device=dev, turn_id=idx, text=text,
                                           mode=mode, guest=False, child=True)]

    async def go() -> None:
        await brain.startup()
        try:
            await say("t1", "Why is the sky blue?")
            await say("t2", "Because sunlight bounces around")
            await say("t3", "What?")
            await say("t4", "How do rainbows form?", mode="private")
            await say("t5", "Maybe from rain?")
            await say("t6", "Why do cats purr?", mode="off_the_record")
            await say("t7", "Because they are happy")
            monkeypatch.setattr(socratic, "ASK_FIRST_TTL_S", 0.0)
            await say("t8", "Why is grass green?")
            await say("t9", "Because of leaves")
        finally:
            await brain.shutdown()

    asyncio.run(go())

    # Turn 1: ask; Turn 2: explain (session only keeps a flag, no copied words); Turn 3: normal ("What?")
    assert ASK_FIRST_PROMPT in stub.systems[0] and ASK_FIRST_EXPLAIN_PROMPT not in stub.systems[0]
    assert ASK_FIRST_EXPLAIN_PROMPT in stub.systems[1] and ASK_FIRST_PROMPT not in stub.systems[1]
    assert ASK_FIRST_PROMPT not in stub.systems[2] and ASK_FIRST_EXPLAIN_PROMPT not in stub.systems[2]
    # Private and off-the-record turns do not set the follow-up explain flag; expired TTL does not either.
    assert ASK_FIRST_PROMPT in stub.systems[3] and ASK_FIRST_EXPLAIN_PROMPT not in stub.systems[4]
    assert ASK_FIRST_PROMPT in stub.systems[5] and ASK_FIRST_EXPLAIN_PROMPT not in stub.systems[6]
    assert "Why do cats purr?" not in stub.systems[6]
    assert ASK_FIRST_PROMPT in stub.systems[7] and ASK_FIRST_EXPLAIN_PROMPT not in stub.systems[8]
    assert all(ASK_FIRST_NOTE in s for s in stub.systems)
