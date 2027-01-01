"""Unattended solo-game probe: Go Luna plays the human turn against local Librarian.

Usage: python evals/questions/zero_player.py CORE_CONFIG.json (with the core's environment).
Only synthetic game text is used.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core-py"))

from household.config import load_config  # noqa: E402
from household.llm import AbortableOpenAIToolChat, CancelHandle  # noqa: E402
from household.questions import Questions, RoomQuestions, ai_question, parse_generated_question  # noqa: E402
from household.questions_judge import DecisionQuestionsJudge  # noqa: E402
from onmysayso_providers.opencode_go import OpenCodeGo, OpenCodeGoError  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: zero_player.py CORE_CONFIG.json")
    cfg = load_config(Path(sys.argv[1]))
    local = AbortableOpenAIToolChat(cfg.llm.model, cfg.llm.url, api_key=cfg.llm.api_key,
                                   timeout=12, label_prefix="local", headers=cfg.llm.headers, body=cfg.llm.body)
    go = OpenCodeGo(timeout=8, retries=0)
    decision = DecisionQuestionsJudge(go)
    games = Questions()
    room = RoomQuestions(games, "simulation", "zero-player", "luna")
    opened = room.command("Start solo game of questions now")
    assert opened is not None and "Player 1, serve" in opened
    rng = Random(42)
    counts = {"turns": 0, "faults": 0, "judge_errors": 0, "ai_unavailable": 0,
              "stuck": 0, "generation_errors": 0, "decision_unavailable": 0,
              "local_judge_parse_errors": 0}
    rulings: Counter[str] = Counter()
    examples: list[tuple[str, str, str, str]] = []

    def local_json(instruction: str, previous: str, *, history: bool = False) -> str:
        messages = [{"role": "system", "content": instruction + " Return only JSON."},
                    {"role": "user", "content": json.dumps({"previous": previous,
                     "recent_moves": room.judge_facts().get("recent_moves", [])[-4:] if history else []})}]
        return "".join(value for kind, value in local.chat(messages, [], cancel=CancelHandle()) if kind == "text")

    def opponent(previous: str) -> str | None:
        def generate(p: str) -> str | None:
            instruction = ("You are a witty player in a game where you answer questions with related questions. "
                           "Ask one short, natural question responding to the previous question. "
                           "Begin directly with a question word. Return {\"question\": \"your question\"}.")
            for attempt in range(2):
                question = parse_generated_question(local_json(
                    instruction + (" Your previous output was malformed. Reply with one complete question."
                                   if attempt else ""), p, history=True))
                if question:
                    return question
            return None
        return ai_question(previous, generate, lambda seconds: None, rng=rng)

    def judge(previous: str, reply: str) -> str | None:
        ruling = decision.judge(previous, reply, room.judge_facts())
        if ruling is not None:
            role = "librarian" if games._games[("simulation", "zero-player")].turn != "luna" else "luna"
            rulings[f"{role}:{ruling}"] += 1
            if ruling != "ok" and len(examples) < 12:
                examples.append((role, previous, reply, ruling))
            return ruling
        counts["decision_unavailable"] += 1
        raw = ""
        try:
            raw = local_json(
                "Umpire Game of Questions. Allow indirect questions and missing punctuation. "
                "For a clear statement, repetition, off-topic question, or filler, return the matching fault. "
                "Otherwise return none. Return {\"fault\":\"none|statement|non sequitur|hesitation|repetition\"}.",
                previous + "\nReply: " + reply)
            fault = json.loads(raw).get("fault")
            return "ok" if fault == "none" else fault
        except (ValueError, KeyError):
            counts["local_judge_parse_errors"] += 1
            print("local judge parse error:", repr(raw[:180]), flush=True)
            return None

    max_turns = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    capture_games = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    completed_games = 0
    game = games._games[("simulation", "zero-player")]
    for turn in range(max_turns):
        game = games._games[("simulation", "zero-player")]
        if game.score.finished:
            break
        if game.turn != "luna":
            counts["stuck"] += 1
            break
        previous = game.previous or "Opening serve: ask any question."
        try:
            raw, _, _ = go.chat(
                "gpt-6-luna",
                "Play Game of Questions. Ask one short, natural question that responds to the previous question. "
                "For an opening serve, ask any question. Return only JSON: {\"question\":\"your question\"}.",
                json.dumps({"previous": previous}), max_tokens=512,
                json_schema={"type": "object", "properties": {"question": {"type": "string"}},
                             "required": ["question"], "additionalProperties": False})
            question = parse_generated_question(raw)
        except OpenCodeGoError as e:
            print("generation provider error:", type(e).__name__, flush=True)
            counts["generation_errors"] += 1
            break
        if not question:
            print("generation parse error: luna", repr(raw[:180]), flush=True)
            counts["generation_errors"] += 1
            break
        result = room.command(question, judge, opponent)
        if capture_games:
            print(f"exchange {turn + 1}: Luna: {question}", flush=True)
            print(f"  Librarian/umpire: {result or '(silent)'}", flush=True)
            print(f"  score: points={game.score.points} games={game.score.games} sets={game.score.sets}", flush=True)
        counts["turns"] += 1
        counts["faults"] += int(bool(result and "Fault" in result))
        counts["judge_errors"] += int(bool(result and "could not be judged" in result))
        counts["ai_unavailable"] += int(bool(result and "AI player is unavailable" in result))
        if (turn + 1) % 10 == 0:
            print("progress", counts, "games", game.score.games, "sets", game.score.sets, flush=True)
        completed_games = sum(game.score.games) + sum(sum(pair) for pair in game.score.set_scores)
        if capture_games and completed_games >= capture_games:
            break
    print("final", counts, "finished", game.score.finished, "games", game.score.games,
          "sets", game.score.sets, "decision_disabled", decision.disabled, flush=True)
    print("rulings", dict(rulings), flush=True)
    for example in examples:
        print("sample", *example, sep=" | ", flush=True)


if __name__ == "__main__":
    main()
