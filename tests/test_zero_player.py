"""Regression tests for real defects caught by pyright in evals/questions/zero_player.py."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from evals.questions import zero_player


def _setup(monkeypatch, *, local_exc=None, open_returns="Player 1, serve"):
    class FakeLLM:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, messages, tools, cancel=None):
            if local_exc is not None:
                raise local_exc
            return [("text", '{"question": "Why?"}')]

    class FakeGo:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            return ('{"question": "Ready?"}', None, None)

    class FakeJudge:
        disabled = False

        def __init__(self, go):
            pass

        def judge(self, previous, reply, facts):
            return None

    class FakeRoom:
        def __init__(self, games, channel, room, player):
            self.games = games
            self.key = (channel, room)
            games._games[self.key] = SimpleNamespace(
                turn="luna",
                previous=None,
                score=SimpleNamespace(finished=False, points=[0, 0], games=[0, 0], sets=[0, 0], set_scores=[]),
            )

        def command(self, text, judge=None, opponent=None):
            if text.startswith("Start solo"):
                return open_returns
            if judge is not None:
                judge("Opening?", "Why?")
            return ""

        def judge_facts(self):
            return {"recent_moves": []}

    fake_cfg = SimpleNamespace(llm=SimpleNamespace(model="m", url="http://127.0.0.1:1", api_key="", headers={}, body={}))
    monkeypatch.setattr(zero_player, "load_config", lambda _p: fake_cfg)
    monkeypatch.setattr(zero_player, "AbortableOpenAIToolChat", FakeLLM)
    monkeypatch.setattr(zero_player, "OpenCodeGo", FakeGo)
    monkeypatch.setattr(zero_player, "DecisionQuestionsJudge", FakeJudge)
    monkeypatch.setattr(zero_player, "RoomQuestions", FakeRoom)
    monkeypatch.setattr(sys, "argv", ["zero_player.py", "0"])


def test_judge_error_before_raw_assigned_does_not_raise_unbound_local(monkeypatch, capsys):
    _setup(monkeypatch, local_exc=ValueError("bad model reply"))
    # zero_player.main reads max_turns from sys.argv[1]; patch open_returns and run 1 turn via monkeypatching range.
    monkeypatch.setattr(sys, "argv", ["zero_player.py", "1"])
    zero_player.main()
    out = capsys.readouterr().out
    assert "local judge parse error: ''" in out
    assert "'local_judge_parse_errors': 1" in out


def test_main_with_zero_turns_does_not_raise_unbound_game(monkeypatch, capsys):
    _setup(monkeypatch)
    zero_player.main()
    out = capsys.readouterr().out
    assert "final " in out and "'turns': 0" in out


def test_main_with_none_command_reply_raises_assertion_error_not_type_error(monkeypatch):
    _setup(monkeypatch, open_returns=None)
    with pytest.raises(AssertionError):
        zero_player.main()
