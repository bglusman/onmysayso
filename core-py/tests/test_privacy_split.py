"""Three things that "private" used to mix: just for me, off the record, keep this at home.

Every turn here goes through the real endpoint. The models are fakes that keep everything they were sent, so "a hosted
model never saw it" is read from what reached the hosted fakes.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
import sys
from pathlib import Path
from typing import Any

import pytest
from onmysayso_memory.memory import Privacy, keeps_at_home

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.brain import NO_MODEL_FOR_PRIVATE, CANNOT_KEEP_HOME, UNSURE_WAKE_QUESTION
from household.config import LLMEndpoint, endpoint_is_private_capable
from household.memory_view import MAX_HISTORY_TURNS
from household.request_log import RequestLog
from household.llm import CancelHandle
from household.skill_router import SkillRouter, pick_listed
from household.policy import decide_turn
from test_gateway_ws import _text_of, _WSSession
from test_skill_router import FakeDecisionClient, FakeLLM, _dice_registry, _make_app

SECRET = "the biopsy is on Thursday"
NEW = "<new connection>"
ALICE = "@alice:example.org"


class Decider(FakeDecisionClient):
    """Also answers the addressed check, and keeps all that it was sent."""

    def __init__(self, *, meant: float = 0.9) -> None:
        super().__init__()
        self.meant = meant
        self.states: list[str] = []

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> Any:
        self.states.append(state)
        return super().choose(model, state, instructions, options)

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> Any:
        self.states.append(state)
        return {"addressed": self.meant}, None, 1.0

    def sent(self) -> str:
        return json.dumps([self.states, [c[1:] for c in self.calls]])


class HostedLLM(FakeLLM):
    name = "hosted:stub-hosted"


class House:
    def __init__(self, tmp_path: Path, *, local_decisions: bool = True, hosted_chat: bool = False,
                 private_llm: bool = True, decisions: dict[str, Any] | None = None, room: bool = False) -> None:
        self.room = room  # a room satellite, where each turn says whether it followed the wake word (the addressed check)
        self.hosted_decider, self.local_decider = Decider(), Decider()
        self.local, self.hosted_llm = FakeLLM(), HostedLLM()
        self.app, self.cfg = _make_app(
            tmp_path, self.local, skills=_dice_registry(),
            decision_client=self.hosted_decider,
            local_decision_client=self.local_decider if local_decisions else None,
            decisions_cfg={"router": "gemini-decision-2", **(decisions or {})},
            gateway_cfg={"attested_adult_caps": "all", "demote_below": 0.15, "demote_after_consecutive": 2} if room else None,
        )
        self.brain: Any = self.cfg.brain
        self.brain._llm_private_capable = private_llm
        if hosted_chat:
            self.brain._hosted_llm = self.hosted_llm

    def say(self, *texts: str, hint: str | None = None) -> list[str]:
        """One run of the house. ``NEW`` among the texts: what follows is a new connection, with no conversation.
        ``hint`` goes with the first turn only."""
        replies: list[str] = []
        batches: list[list[str]] = [[]]
        for text in texts:
            if text == NEW:
                batches.append([])
            else:
                batches[-1].append(text)

        async def main() -> None:
            await self.brain.startup()
            try:
                n = 0
                for batch in batches:
                    async with _WSSession(self.app) as s:
                        await self._join(s)
                        for at, text in enumerate(batch):
                            turn = {"type": "turn.start", "turn_id": f"p{n}", "input": "text", "text": text}
                            if self.room:
                                turn |= {"speaker": {"account": ALICE}, "turn_source": "wake" if at == 0 else "followup"}
                            if hint and n == 0:
                                turn["privacy_hint"] = hint
                            await s.send(turn)
                            replies.append(_text_of(await s.until("reply.done")))
                            self.state = next(iter(self.brain._sessions.values()))
                            n += 1
                self.brain._log_memory.db.commit()
                self.rows = {r[0]: r[1] for r in self.brain._log_memory.db.execute("SELECT text, visibility FROM events")}
            finally:
                await self.brain.shutdown()

        asyncio.run(main())
        return replies

    async def _join(self, s: _WSSession) -> None:
        if not self.room:
            assert (await s.hello("hh-alice", "alice-secret-token"))["type"] == "hello.ok"  # type: ignore[index]
            return
        assert (await s.hello("matrix-gw", "gw-secret-token", room="!r:example.org"))["type"] == "hello.ok"  # type: ignore[index]
        await s.send({"type": "speaker.identify", "account": ALICE, "method": "voice", "score": 0.9})
        await s.recv()

    def hosted_saw(self) -> str:
        return self.hosted_decider.sent() + json.dumps(self.hosted_llm.requests)


# ----------------------------------------------------------------------------------------------------- just for me


@pytest.mark.parametrize("first", [f"just for me, {SECRET}", f"keep this private, {SECRET}"])
def test_a_household_private_memory_no_longer_stops_the_hosted_decision_model(tmp_path: Path, first: str) -> None:
    house = House(tmp_path, decisions={"addressed": "off"})
    house.say(first, NEW, "roll a die")
    assert "biopsy" in json.dumps(house.local.requests), "positive control: the private memory is in the home model's prompt"
    assert house.hosted_decider.calls[-1][1] == '{"utterance": "roll a die"}'


def test_a_just_for_me_turn_sends_the_hosted_decision_model_its_words_and_nothing_else(tmp_path: Path) -> None:
    house = House(tmp_path, room=True, decisions={"addressed": "on"})
    house.say(SECRET, NEW, "just for me, roll a die", hint="private")
    assert [x for x in house.hosted_decider.states if "roll a die" in x and "source" in x], "the addressed check"
    assert "previous_reply" not in house.hosted_decider.sent()


def test_an_earlier_private_reply_is_not_sent_with_the_next_words(tmp_path: Path) -> None:
    house = House(tmp_path, room=True, decisions={"addressed": "on"})
    house.say(f"just for me, {SECRET}", "and another thing")
    later = [x for x in house.hosted_decider.states if "another thing" in x and "source" in x]
    assert later and all("biopsy" not in x and "previous_reply" not in x for x in later)


# --------------------------------------------------------------------------------------------------- off the record


def test_off_the_record_is_about_saving_and_still_allows_the_hosted_decision_model(tmp_path: Path) -> None:
    house = House(tmp_path, room=True, decisions={"addressed": "on"})
    house.say(f"off the record, {SECRET}", "roll a die")
    assert "biopsy" in house.hosted_decider.sent() and "roll a die" in house.hosted_decider.sent()
    assert not any("biopsy" in text for text in house.rows)


# ------------------------------------------------------------------------------------------------- keep this at home


@pytest.mark.parametrize("hosted_chat", [False, True])
def test_no_hosted_model_ever_sees_a_turn_kept_at_home_or_what_follows_it(tmp_path: Path, hosted_chat: bool) -> None:
    house = House(tmp_path, room=True, hosted_chat=hosted_chat, decisions={"addressed": "on"})
    replies = house.say(f"keep this at home: {SECRET}", "and is that serious", "roll a die")
    assert house.local.requests, "positive control: the model at home answered"
    assert CANNOT_KEEP_HOME not in replies
    assert "biopsy" not in house.hosted_saw() and "keep this at home" not in house.hosted_saw()
    assert house.hosted_decider.states == [] and house.hosted_decider.calls == []
    assert house.rows[f"keep this at home: {SECRET}"] == "person"
    assert house.hosted_llm.requests == [], "nothing later in this conversation is answered outside either"


def test_what_was_kept_at_home_is_not_told_to_a_hosted_model_in_a_later_conversation(tmp_path: Path) -> None:
    house = House(tmp_path, hosted_chat=True)
    house.say(f"keep that at home: {SECRET}", NEW, "tell me something nice")
    assert house.hosted_llm.requests, "positive control: a hosted model answered the later turn"
    assert "biopsy" not in house.hosted_saw()


@pytest.mark.parametrize("missing", [{"local_decisions": False}, {"private_llm": False},
                                     {"private_llm": False, "hosted_chat": True}])
def test_without_both_models_at_home_it_says_it_cannot_and_asks_no_model(tmp_path: Path, missing: dict[str, Any]) -> None:
    house = House(tmp_path, decisions={"addressed": "on"}, **missing)
    assert house.say(f"keep this at home: {SECRET}") == [CANNOT_KEEP_HOME]
    assert house.local.requests == [] and house.hosted_llm.requests == []
    for decider in (house.hosted_decider, house.local_decider):
        assert decider.states == [] and decider.calls == []


def test_a_household_model_route_rule_cannot_send_a_kept_turn_to_the_hosted_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    house = House(tmp_path, hosted_chat=True)
    real = house.brain._policy.decide

    def hosted_always(name: str, facts: Any) -> Any:
        res = real(name, facts)
        if name == "model_route":
            object.__setattr__(res.value, "use_hosted", True)
        return res

    monkeypatch.setattr(house.brain._policy, "decide", hosted_always)
    house.say(f"keep this at home: {SECRET}")
    assert house.hosted_llm.requests == [] and house.local.requests


def test_a_yes_to_was_that_for_me_brings_back_what_was_to_be_kept_at_home(tmp_path: Path) -> None:
    house = House(tmp_path, room=True, hosted_chat=True, decisions={"addressed": "on", "addressed_wake_threshold": 0.5})
    house.local_decider.meant = 0.4  # unsure: the core asks
    replies = house.say(f"keep this at home: {SECRET}", "yes")
    assert replies[0] == UNSURE_WAKE_QUESTION
    assert "biopsy" in json.dumps(house.local.requests)
    assert "biopsy" not in house.hosted_saw()


def test_no_rule_lets_a_kept_turn_out() -> None:
    class SaysYes:
        def decide(self, name: str, facts: Any) -> Any:
            from household.decisions import DecisionResult, DecisionStatus, HostedAllowedOutcome
            return DecisionResult(DecisionStatus.DECIDED, HostedAllowedOutcome(allowed=True))

    turn = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    turn = replace(turn, dispatcher=SaysYes())  # type: ignore[arg-type]
    assert turn.hosted_allowed and turn.decision_model_may_hear and turn.decision_model_may_pick
    kept = replace(turn, kept_home=True)
    assert not (kept.hosted_allowed or kept.decision_model_may_hear or kept.decision_model_may_pick)
    after = replace(turn, after_kept_home=True)
    assert not (after.decision_model_may_hear or after.decision_model_may_pick)


def test_who_may_not_use_hosted_models_still_may_not() -> None:
    for ceiling, user, guest in (("child", "Sam", False), ("adult", "Alice", True), ("unknown", None, False)):
        turn = decide_turn(ceiling=ceiling, user=user, mode="private", guest_hint=guest)
        assert not turn.decision_model_may_hear and not turn.hosted_allowed, ceiling
    private = decide_turn(ceiling="adult", user="Alice", mode="private", guest_hint=False)
    assert private.decision_model_may_hear and private.decision_model_may_pick and private.hosted_allowed
    stays_home = replace(private, context_private=True)  # what was saved as private is in the prompt
    assert stays_home.decision_model_may_hear and not stays_home.decision_model_may_pick and not stays_home.hosted_allowed


def test_the_spoken_words() -> None:
    assert keeps_at_home("Keep this at home: hello") and keeps_at_home("keep that at  home") and keeps_at_home("keep it at home")
    assert not keeps_at_home("keep the dog at home")
    for text in ("just for me", "keep this at home", "private"):
        assert Privacy().phrase_mode(text) == "private", text


# ----------------------------------------------------------------------------------- private matters on hosted turns


def test_a_private_matter_named_on_a_hosted_turn_is_stored_for_the_speaker_alone(tmp_path: Path) -> None:
    house = House(tmp_path, hosted_chat=True)
    house.say(f"just for me, {SECRET}", NEW, "when is my biopsy", NEW, "tell me something nice")
    assert any("biopsy" in json.dumps(r["messages"][-1]) for r in house.hosted_llm.requests), "routed as before"
    assert "Thursday" not in json.dumps(house.hosted_llm.requests[1:]), "what was saved as private is not told later"
    assert house.rows["when is my biopsy"] == "person"
    assert house.rows["tell me something nice"] == "household"


@pytest.mark.parametrize("failure", [RuntimeError("model down"), TimeoutError()])
def test_a_kept_turn_that_gets_no_reply_still_keeps_the_conversation_at_home(tmp_path: Path, failure: Exception) -> None:
    house = House(tmp_path, room=True, hosted_chat=True, decisions={"addressed": "on"})
    real, calls = house.local.chat, []

    def fails_once(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise failure
        return real(*args, **kwargs)

    house.local.chat = fails_once
    house.say(f"keep this at home: {SECRET}", "is that serious")
    assert len(calls) == 2, "positive control: both turns asked the model at home"
    assert house.hosted_llm.requests == [] and house.hosted_decider.states == [] and house.hosted_decider.calls == []


def test_the_conversation_stays_at_home_after_the_kept_turn_has_left_the_window(tmp_path: Path) -> None:
    house = House(tmp_path, room=True, hosted_chat=True, decisions={"addressed": "on"})
    house.say(f"keep it at home: {SECRET}", *(f"tell me something nice {n}" for n in range(MAX_HISTORY_TURNS + 1)))
    assert len(house.local.requests) == MAX_HISTORY_TURNS + 2
    assert house.hosted_llm.requests == [] and house.hosted_decider.states == [] and house.hosted_decider.calls == []


def test_a_refused_request_to_keep_at_home_is_not_repeated_to_a_hosted_model(tmp_path: Path) -> None:
    house = House(tmp_path, hosted_chat=True, local_decisions=False)
    replies = house.say(f"keep this at home: {SECRET}", "tell me something nice")
    assert replies[0] == CANNOT_KEEP_HOME
    assert house.hosted_llm.requests, "positive control: a hosted model answered the later turn"
    assert "biopsy" not in house.hosted_saw()



@pytest.mark.parametrize("kept", [False, True])
def test_after_a_kept_turn_a_game_is_not_judged_or_reviewed_outside(tmp_path: Path, kept: bool) -> None:
    house = House(tmp_path, room=True, hosted_chat=True)
    judged, queued = [], []

    class Judge:
        disabled = False

        def judge(self, previous: str, current: str, facts: dict) -> str:
            judged.append(current)
            return "ok"

    house.brain._questions_judge = Judge()
    house.brain.questions._review_sink = queued.append
    first = [f"keep this at home: {SECRET}"] if kept else []
    games, kept_in = house.brain.questions, []
    keep_local = games.keep_local

    def noted(*args: Any) -> Any:
        kept_in.append(1)
        return keep_local(*args)

    games.keep_local = noted  # the game itself is gone once the room has hung up
    house.say(*first, "start solo game of questions now", "are you ready?", "do you like tea?")
    assert bool(judged) is not kept
    assert bool(kept_in) is kept, "nor sent out for review later"
    if kept:
        assert queued == [] and house.hosted_llm.requests == []


@pytest.mark.parametrize("which", ["llm", "decisions"])
def test_a_company_model_marked_private_capable_cannot_keep_anything_at_home(tmp_path: Path, which: str) -> None:
    house = House(tmp_path, decisions={"addressed": "on"})
    cfg = house.brain._cfg
    away = LLMEndpoint(url="https://models.example.com/v1", model="m", private_capable=True)
    assert endpoint_is_private_capable(away), "positive control: the household lets it read private memories"
    house.brain._cfg = replace(cfg, llm=away) if which == "llm" else replace(cfg, decisions=replace(cfg.decisions, local=away))
    assert house.say(f"keep this at home: {SECRET}") == [CANNOT_KEEP_HOME]
    assert house.local.requests == [] and house.local_decider.states == [] and house.local_decider.calls == []



# ------------------------------------------------------------------------------------------- a setting is a promise


@pytest.mark.parametrize("room", [True, False])  # a gateway hands the hint to the brain; a client of one person's does not
@pytest.mark.parametrize("hint", ["private", "off_the_record"])
def test_a_client_set_to_a_privacy_mode_keeps_its_words_from_companies(tmp_path: Path, hint: str, room: bool) -> None:
    house = House(tmp_path, hosted_chat=True, room=room)
    house.say(f"{SECRET}", hint=hint)
    assert "biopsy" not in house.hosted_saw() and "biopsy" in json.dumps(house.local.requests)


@pytest.mark.parametrize("mode", ["private", "off_the_record"])
def test_a_device_set_to_a_privacy_mode_keeps_its_words_from_companies(tmp_path: Path, mode: str) -> None:
    house = House(tmp_path, hosted_chat=True)
    records = house.brain._records
    records["hh-alice"] = replace(records["hh-alice"], default_mode=mode)
    house.say(f"{SECRET}")
    assert "biopsy" not in house.hosted_saw() and "biopsy" in json.dumps(house.local.requests)


# ----------------------------------------------------------------------- "just for me" about something saved that way


def _asked_after_saving(house: House, question: str) -> str:
    """One run of the house: something is saved as private, then ``question`` is asked in a new conversation."""
    return house.say(f"keep this private: {SECRET}", NEW, question)[-1]


def _asking(llm: FakeLLM, question: str) -> str:
    return json.dumps([r for r in llm.requests if question in json.dumps(r)])


ABOUT_IT = "just for me, what was the biopsy?"


def test_just_for_me_about_something_saved_as_private_is_answered_at_home_with_it(tmp_path: Path) -> None:
    house = House(tmp_path, hosted_chat=True)
    house.local.tool_call = ("memory_search", {"query": "biopsy"})  # what a model does to answer it
    _asked_after_saving(house, ABOUT_IT)
    assert _asking(house.hosted_llm, "what was the biopsy") == "[]"
    assert "Thursday" in _asking(house.local, "what was the biopsy")


def test_just_for_me_about_something_else_may_still_use_the_hosted_model(tmp_path: Path) -> None:
    house = House(tmp_path, hosted_chat=True)
    _asked_after_saving(house, "just for me, what is a good soup?")
    asked = _asking(house.hosted_llm, "a good soup")
    assert asked != "[]" and "Thursday" not in asked


def test_without_a_model_at_home_it_says_it_cannot_read_what_was_saved(tmp_path: Path) -> None:
    house = House(tmp_path, hosted_chat=True, private_llm=False)
    reply = _asked_after_saving(house, ABOUT_IT)
    assert reply.startswith(NO_MODEL_FOR_PRIVATE) and "Thursday" not in _asking(house.hosted_llm, "what was the biopsy")


# ------------------------------------------------------------------------------------------ a refusal writes nothing


def test_a_refused_request_to_keep_at_home_is_written_nowhere(tmp_path: Path) -> None:
    house = House(tmp_path, decisions={"addressed": "off"})
    cfg = house.brain._cfg
    house.brain._cfg = replace(cfg, llm=LLMEndpoint(url="https://models.example.com/v1", model="m", private_capable=True))
    house.brain._request_log = RequestLog(tmp_path / "requests", keep_days=1)
    replies = house.say(f"keep this at home: {SECRET}", "what is a good soup?", NEW, "what did I say about the biopsy?")
    assert replies[0] == CANNOT_KEEP_HOME
    asked = json.dumps(house.local.requests)  # the fake that stands in for the company's model here
    assert "a good soup" in asked and "the biopsy?" in asked and "Thursday" not in asked
    assert "Thursday" not in json.dumps(house.rows)
    assert "Thursday" not in repr(house.brain._marked_moments._ring if hasattr(house.brain._marked_moments, "_ring") else vars(house.brain._marked_moments))
    logged = "".join(p.read_text() for p in (tmp_path / "requests").rglob("*") if p.is_file())
    assert "a good soup" in logged and "Thursday" not in logged


@pytest.mark.parametrize("kept", [True, False])
def test_kept_at_home_stays_when_the_same_voice_goes_on_at_another_access_level(tmp_path: Path, kept: bool) -> None:
    house = House(tmp_path, room=True, hosted_chat=True, decisions={"addressed": "off"})
    # The first turn is limited to a teen's rights: its history is another one than that of the turns after it.
    house.say(f"keep this at home: {SECRET}" if kept else "roll a die", "what is a good soup?", hint="teen")
    assert {k.level for k in house.state.histories} == {"teen", "adult"}, "positive control: two histories"
    assert ("a good soup" in json.dumps(house.hosted_llm.requests)) is not kept


@pytest.mark.parametrize("words", ["off-the-record, marigold", "Off - the - record: marigold", "keep-this-private, marigold"])
def test_a_hyphen_is_heard_like_a_space(tmp_path: Path, words: str) -> None:
    assert Privacy().phrase_mode(words) == ("private" if "private" in words else "off_the_record")
    house = House(tmp_path)
    house.say(words)
    if "record" in words.lower():
        assert "marigold" not in json.dumps(house.rows)


@pytest.mark.parametrize("words", ["keep this, at home: marigold", "Keep that, at home, marigold"])
def test_a_comma_does_not_hide_keep_this_at_home(words: str) -> None:
    assert keeps_at_home(words)
    assert not keeps_at_home("keep the dog. At home it is quiet")


@pytest.mark.parametrize("private_in_talk", [False, True])
def test_a_pick_from_a_fixed_list_is_not_asked_of_a_hosted_model_once_something_private_is_in_the_talk(private_in_talk: bool) -> None:
    client = FakeDecisionClient(scores={"solo": 0.99, "none": 0.01})
    turn = replace(decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False), context_private=private_in_talk)
    assert turn.decision_model_may_hear, "its words alone may go"
    pick_listed(SkillRouter(client), "let us play", {"solo": "one player"}, "Which?", decision=turn, cancel=CancelHandle(),
                remaining_s=5.0)
    assert bool(client.calls) is not private_in_talk
