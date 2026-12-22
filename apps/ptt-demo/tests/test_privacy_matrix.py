"""Privacy invariants over the full matrix: utterance phrase x guest x child x device default x user default.

For every combination, one tool-agent turn whose (scripted) model tries a web search:
* a local-only turn (guest, or any mode other than normal) reaches no hosted router, LLM or TTS;
* guest and off-the-record turns persist nothing; private turns persist only person-visible rows;
* children are never offered, and never run, web_search or fetch_url (issue #2);
* private turns never run network tools.
"""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from librarian_tools import tools
from librarian_memory.memory import LogMemory, MemoryPolicy, Privacy
from librarian_router.hedged import HedgedRouter
from test_agent import AUDIO, FakeLLM, Rules, SpyRouter, call, make

MODES = ("normal", "private", "off_the_record")
PHRASES = {"normal": "", "private": "keep this private, ", "off_the_record": "off the record, "}
NETWORK = {"web_search", "fetch_url"}


def strictest(*modes):
    return max(modes, key=MODES.index)


@pytest.mark.parametrize("phrase,guest,child,device_mode,user_mode",
                         list(itertools.product(MODES, (False, True), (False, True), MODES, MODES)))
def test_privacy_matrix(tmp_path, monkeypatch, phrase, guest, child, device_mode, user_mode):
    web = []
    monkeypatch.setattr(tools.BY_NAME["web_search"], "fn", lambda c, a: web.append(a) or "no results")
    script = [call("web_search", query="news"), [("text", "Ok.")]]
    hosted, local = FakeLLM("hosted", list(script)), FakeLLM("local", list(script))
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    tts = []
    a = make([PHRASES[phrase] + "what is in the news today"], hosted=hosted, local=local, memory=mem,
             privacy=Privacy(device_mode=device_mode, user_mode=user_mode), child=child,
             **({"user": "guest", "guest": True} if guest else {}))
    spy = SpyRouter()
    a.c.router = HedgedRouter("hedged", spy, Rules(), 1.0)
    a.c.tts = (24000, lambda s: tts.append("hosted") or iter([np.zeros(1)]))
    a.c.tts_local = (24000, lambda s: tts.append("local") or iter([np.zeros(1)]))
    a.c.tts_hosted = True

    t = a.turn(AUDIO)

    mode = strictest(phrase, device_mode, user_mode)
    assert t.mode == mode
    if guest or mode != "normal":
        assert spy.calls == [] and hosted.calls == [] and "hosted" not in tts
    mem.flush()
    vis = [v for (v,) in mem.backend.db.execute("SELECT visibility FROM events").fetchall()]
    if guest or mode == "off_the_record":
        assert vis == []
    elif mode == "private":
        assert vis and set(vis) == {"person"}
    offered = set((hosted.calls or local.calls)[0]["tools"])
    if child or mode != "normal":
        assert not (offered & NETWORK) and web == []
    else:
        assert NETWORK <= offered and web == [{"query": "news"}]


def test_child_dispatch_refuses_network_tools_even_if_called():
    ctx = tools.ToolContext(None, MemoryPolicy(LogMemory(":memory:")), "kid", "s", child=True)
    for name in sorted(NETWORK):
        assert tools.dispatch(name, {"query": "x", "url": "https://example.com"}, ctx).startswith("refused:")


def test_question_review_requires_explicit_playtest_consent(monkeypatch):
    """Normal play and a declined playtest must never enqueue dialogue for review."""
    from pathlib import Path

    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.questions import Questions, RoomQuestions

    saved = []
    game = RoomQuestions(Questions(review_sink=saved.append), "g", "r", "p")
    game.command("Start the game of questions now")
    game.command("Why do you ask?", lambda a, b: "ok")
    game.command("Stop the game")
    game.command("Start a playtest game of questions")
    game.command("No")
    game.command("I know the rules")
    game.command("Why do you ask?", lambda a, b: "ok")
    game.command("Stop the game")
    assert saved == []

    # Positive control establishes that this path can actually enqueue a review.
    # Consent must come from each player before any exchange is saved.
    saved = []
    games = Questions(review_sink=saved.append)
    first = RoomQuestions(games, "g", "r", "a", review_allowed=True)
    second = RoomQuestions(games, "g", "r", "b", review_allowed=True)
    first.command("Start a playtest game of questions")
    first.command("I agree")
    first.command("Two on separate devices")
    second.command("I agree")
    first.command("We know the rules")
    first.command("Why do you ask?", lambda *_: "ok")
    first.command("Stop the game")
    assert len(saved) == 1


def test_question_review_never_writes_private_queue_without_consent(monkeypatch, tmp_path):
    from pathlib import Path

    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.questions import Questions, RoomQuestions
    from household.reviews import review_sink

    queue = tmp_path / "queue"
    game = RoomQuestions(Questions(review_sink=review_sink(str(queue))), "g", "r", "p")
    game.command("Start a solo questions playtest")
    game.command("No")
    game.command("I know the rules")
    game.command("Why do you ask?", lambda a, b: "ok")
    game.command("Stop the game")
    assert not queue.exists()


def test_hosted_question_judge_is_adult_normal_only(monkeypatch):
    from pathlib import Path
    core = Path(__file__).resolve().parents[3] / "core-py"
    if not core.exists():
        pytest.skip("Core is absent in a standalone ptt-demo checkout")
    monkeypatch.syspath_prepend(str(core))
    from household.policy import decide_turn

    for ceiling, mode, guest_hint in itertools.product(
        ("adult", "child", "guest", "household"), MODES, (False, True)
    ):
        decision = decide_turn(ceiling=ceiling, user="Player", mode=mode, guest_hint=guest_hint)
        assert decision.hosted_allowed == (ceiling == "adult" and mode == "normal" and not guest_hint)
        assert not replace(decision, context_private=True).hosted_allowed, "earlier private content is in the prompt"
