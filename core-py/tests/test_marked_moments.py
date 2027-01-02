"""Tests for marked moments ("that was wrong"): matching, policy, storage safety, forget/delete, and real core turns."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import stat
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

CORE_DIR = Path(__file__).resolve().parents[1]
ADMIN_SRC = CORE_DIR.parent / "apps" / "household-admin" / "src"
for p in (CORE_DIR, ADMIN_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from onmysayso_protocol import messages as m  # noqa: E402
from web_client.devices import Device  # noqa: E402

from household.brain import HouseholdBrain  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.decisions import MistakeCaptureFacts, MistakeCaptureOutcome, decide, unwrap_decision  # noqa: E402
from household.llm import BrainError  # noqa: E402
from household.marked_moments import (  # noqa: E402
    NOTHING_TO_SAVE_REPLY,
    NOTED_REPLY,
    MarkedMoments,
    RecentTurn,
    parse_mark,
)
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402
from household.skill_router import SkillRouter  # noqa: E402

ADULT_ACCT = "@pat:example.org"
OTHER_ADULT_ACCT = "@sam:example.org"
TEEN_ACCT = "@lee:example.org"
CHILD_ACCT = "@kid:example.org"


class FakeLLM:
    def __init__(self, reply: str = "Done.") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
        self.calls.append(messages)
        if any("forget" in str(t.get("function", {}).get("name", "")) for t in (tools or [])):
            last_user = next((msg["content"] for msg in reversed(messages) if msg["role"] == "user"), "")
            if isinstance(last_user, str) and "forget" in last_user.lower():
                topic = last_user.lower().split("about", 1)[-1].strip(" .?!")
                yield ("calls", [{"id": "c1", "name": "forget", "args": {"what": topic}}])
                return
        yield ("text", self.reply)


class ScriptedNoul:
    """Returns a configured probability per utterance substring."""

    def __init__(self, scores: dict[str, float], default: float = 0.9) -> None:
        self.scores = scores
        self.default = default

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, questions
        text = json.loads(state).get("utterance", "").lower()
        for needle, score in self.scores.items():
            if needle in text:
                return {"addressed": score}, None, 1.0
        return {"addressed": self.default}, None, 1.0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, state, instructions
        return {k: (0.99 if k == "none" else 0.01) for k in options}, None, 1.0


class FakeConn:
    def __init__(self, room: str = "kitchen", *, in_house: bool = True, satellite_kind: str = "room_speaker") -> None:
        self.room = room
        self.in_house = in_house
        self.satellite_kind = satellite_kind
        self.smoke = False
        self.busy = False
        self.caps: dict[str, Any] = {}
        self.sent: list[Any] = []

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)

    async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
        self.sent.append((code, msg, turn_id))

    async def send_stoppable(self, stoppable: bool, playing: bool) -> None:
        self.sent.append((stoppable, playing))


def _tok(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _make_cfg(
    tmp_path: Path,
    *,
    devices: list[dict[str, Any]] | None = None,
    places: dict[str, Any] | None = None,
    decisions: dict[str, Any] | None = None,
    debug: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> Any:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": devices
        if devices is not None
        else [
            {
                "device_id": "sat-kitchen",
                "token_sha256": _tok("sat-kitchen"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    ADULT_ACCT: {"person": "Pat", "ceiling": "adult"},
                    OTHER_ADULT_ACCT: {"person": "Sam", "ceiling": "adult"},
                    TEEN_ACCT: {"person": "Lee", "ceiling": "teen"},
                    CHILD_ACCT: {"person": "Kid", "ceiling": "child"},
                },
            },
            {
                "device_id": "sat-hall",
                "token_sha256": _tok("sat-hall"),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {ADULT_ACCT: {"person": "Pat", "ceiling": "adult"}},
            },
        ],
        "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
    }
    if places is not None:
        raw["places"] = places
    else:
        raw["ha"] = {"url": "http://127.0.0.1:8123", "dry_run": True}
    if decisions is not None:
        raw["decisions"] = decisions
    if debug is not None:
        raw["debug"] = debug
    if policy is not None:
        raw["policy"] = policy
    return parse_config(raw)


class Clock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2027, 1, 15, 12, 0, 0, tzinfo=UTC)
        self.mono = 1000.0

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.now = self.now + timedelta(seconds=seconds)


def _wire_brain(
    tmp_path: Path,
    *,
    llm: FakeLLM | None = None,
    noul: ScriptedNoul | None = None,
    clock: Clock | None = None,
    policy_specs: dict[str, PolicySpec] | None = None,
    **cfg_kwargs: Any,
) -> tuple[HouseholdBrain, FakeLLM, Clock]:
    cfg = _make_cfg(tmp_path, **cfg_kwargs)
    dispatcher = PolicyDispatcher(engines=default_policy_engines(), policies=policy_specs) if policy_specs else None
    brain = HouseholdBrain(cfg, policy=dispatcher)
    fake_llm = llm or FakeLLM("Okay, done.")
    brain._local_llm = fake_llm  # type: ignore[assignment]
    brain._hosted_llm = None
    if noul is not None:
        brain._skill_router = SkillRouter(None, local_client=noul)  # type: ignore[arg-type]
    clk = clock or Clock()
    brain._marked_moments._now = lambda: clk.now
    brain._marked_moments._mono = lambda: clk.mono
    return brain, fake_llm, clk


def _saved_moments(tmp_path: Path) -> list[dict[str, Any]]:
    folder = tmp_path / "state" / "marked-moments"
    if not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(folder.glob("*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


async def _connect_and_identify(
    brain: HouseholdBrain,
    device_id: str,
    room: str = "kitchen",
    accounts: tuple[str, ...] = (ADULT_ACCT,),
    *,
    in_house: bool = True,
    satellite_kind: str = "room_speaker",
) -> tuple[Device, FakeConn]:
    dev = Device(device_id=device_id, shared=False, token_sha256=_tok(device_id))
    conn = FakeConn(room=room, in_house=in_house, satellite_kind=satellite_kind)
    await brain.on_connect(dev, conn)
    for acct in accounts:
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=acct, score=0.95, method="voice"))
    return dev, conn


async def _say(
    brain: HouseholdBrain,
    dev: Device,
    conn: FakeConn,
    turn_id: str,
    text: str,
    *,
    acct: str | None = ADULT_ACCT,
    mode: str = "normal",
    privacy_hint: str | None = None,
    voice_how: str = "voice",
    turn_source: str | None = "wake",
    playing: bool | None = False,
) -> str:
    speaker = (
        m.TurnSpeaker(account=acct, voice=m.SpeakerVoice(how=voice_how, alike=voice_how == "voice"))
        if acct is not None
        else None
    )
    parts: list[str] = []
    async for chunk in brain.reply(
        conn=conn,
        device=dev,
        turn_id=turn_id,
        text=text,
        mode=mode,
        guest=privacy_hint == "guest",
        child=False,
        speaker=speaker,
        privacy_hint=privacy_hint,
        turn_source=turn_source,
        playing=playing,
    ):
        parts.append(str(chunk))
    return "".join(parts)


# ------------------------------------------------------------------ phrase parsing

@pytest.mark.parametrize(("text", "expected_note"), [
    ("that was wrong", ""),
    ("That was wrong.", ""),
    ("that's wrong", ""),
    ("thats wrong!", ""),
    ("that is wrong", ""),
    ("that is not what I said", ""),
    ("that's not what I said", ""),
    ("that isn't what I said", ""),
    ("you didn't hear me right", ""),
    ("you did not hear me right", ""),
    ("that was wrong, you should have played the book", "you should have played the book"),
    ("that was wrong you should have played the book", "you should have played the book"),
    ("that's wrong. I meant the kitchen", "I meant the kitchen"),
    ("that was wrong: wrong lamp", "wrong lamp"),
    ("that is not what I said — play chapter two", "play chapter two"),
    ("you didn't hear me right, I asked for quiet", "I asked for quiet"),
])
def test_parse_mark_accepts_mark_phrases_and_notes(text: str, expected_note: str) -> None:
    got = parse_mark(text)
    assert got is not None and got.note == expected_note


@pytest.mark.parametrize("text", [
    "",
    "that was wrong of him",
    "that was wrong of me to say",
    "that's wrong to do",
    "that was wrong for her",
    "that was wrong about it",
    "that was wrong in the movie",
    "that was wrong on my part",
    "that was wrong yesterday",
    "that was wrong?",
    "I think that was wrong",
    "he said that was wrong",
    "no, that was wrong of him",
    "tell me if that was wrong",
    "that was nice",
])
def test_parse_mark_rejects_ordinary_talk(text: str) -> None:
    assert parse_mark(text) is None


# ------------------------------------------------------------------ unit policy decision

def test_mistake_capture_builtin_policy() -> None:
    base = dict(
        profile="adult", guest=False, lowered=False, voice_known=True, perhaps_the_tv=False,
        private_turn=False, no_store=False, count_today=0, room="kitchen", place="home",
    )
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**base))) == MistakeCaptureOutcome("with_words", 20)
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "profile": "teen"}))) == MistakeCaptureOutcome("with_words", 20)
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "profile": "child"}))) == MistakeCaptureOutcome("without_words", 20)
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "profile": "guest", "guest": True}))).mode == "none"
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "profile": "unknown", "voice_known": False}))).mode == "none"
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "lowered": True}))).mode == "none"
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "private_turn": True}))).mode == "none"
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "no_store": True}))).mode == "none"
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "perhaps_the_tv": True}))).mode == "none"
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "count_today": 19}))).mode == "with_words"
    assert unwrap_decision(decide("mistake_capture", MistakeCaptureFacts(**{**base, "count_today": 20}))).mode == "none"


# ------------------------------------------------------------------ real core turns

def test_adult_and_teen_save_with_words_and_no_model_called(tmp_path: Path) -> None:
    async def go() -> None:
        brain, llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen", accounts=(ADULT_ACCT, TEEN_ACCT))
        # Request log is OFF by default and must stay untouched.
        assert not (tmp_path / "state" / "request-log").exists()
        assert brain.saves_requests is False

        await _say(brain, dev, conn, "t1", "first turn")
        await _say(brain, dev, conn, "t2", "second turn")
        await _say(brain, dev, conn, "t3", "wrong action here")
        calls_before = len(llm.calls)
        reply = await _say(brain, dev, conn, "t4", "that was wrong, you should have played the book")
        assert reply == NOTED_REPLY
        assert len(llm.calls) == calls_before  # no model asked!

        await _say(brain, dev, conn, "t5", "first alpha", acct=TEEN_ACCT)
        await _say(brain, dev, conn, "t5b", "second beta", acct=TEEN_ACCT)
        calls_before_teen = len(llm.calls)
        assert await _say(brain, dev, conn, "t6", "that's wrong", acct=TEEN_ACCT) == NOTED_REPLY
        assert len(llm.calls) == calls_before_teen

        await brain.shutdown()

    asyncio.run(go())
    assert not (tmp_path / "state" / "request-log").exists()
    moments = _saved_moments(tmp_path)
    assert len(moments) == 2
    adult = next(x for x in moments if x["role"] == "adult")
    teen = next(x for x in moments if x["role"] == "teen")
    assert adult["version"] == 1 and len(adult["id"]) == 12
    assert adult["place"] == "home" and adult["device_id"] == "sat-kitchen" and adult["room"] == "kitchen"
    assert adult["person"] == "Pat" and adult["note"] == "you should have played the book"
    assert len(adult["turns"]) == 3  # last turn + up to two before it
    assert [t["heard"] for t in adult["turns"]] == ["first turn", "second turn", "wrong action here"]
    assert all(set(t) == {"ts", "heard", "reply", "tools", "via", "input", "outcome", "addressed", "mode", "voice_known"} for t in adult["turns"])
    assert teen["person"] == "Lee" and [t["heard"] for t in teen["turns"]] == ["first alpha", "second beta"]
    # Verify private folder/file modes.
    folder_mode = stat.S_IMODE((tmp_path / "state" / "marked-moments").lstat().st_mode)
    assert folder_mode == 0o700
    for p in (tmp_path / "state" / "marked-moments").glob("*.json"):
        assert stat.S_IMODE(p.lstat().st_mode) == 0o600


def test_sentence_like_that_was_wrong_of_him_goes_to_model(tmp_path: Path) -> None:
    async def go() -> None:
        brain, llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        await _say(brain, dev, conn, "t1", "hello there")
        before = len(llm.calls)
        reply = await _say(brain, dev, conn, "t2", "that was wrong of him")
        assert reply != NOTED_REPLY and reply != NOTHING_TO_SAVE_REPLY
        assert len(llm.calls) == before + 1
        await brain.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []


def test_child_is_counted_and_saved_without_words(tmp_path: Path) -> None:
    async def go() -> None:
        brain, llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen", accounts=(CHILD_ACCT,))
        await _say(brain, dev, conn, "t1", "secret kid question", acct=CHILD_ACCT)
        before = len(llm.calls)
        reply = await _say(brain, dev, conn, "t2", "that was wrong I wanted a story", acct=CHILD_ACCT)
        assert reply == NOTED_REPLY
        assert len(llm.calls) == before
        assert brain._marked_moments.count_today("Kid") == 1
        await brain.shutdown()

    asyncio.run(go())
    [saved] = _saved_moments(tmp_path)
    assert saved["role"] == "child" and saved["person"] == "Kid"
    assert saved["note"] == ""
    assert saved["turns"][-1]["heard"] == "" and saved["turns"][-1]["reply"] == ""
    assert "story" not in json.dumps(saved) and "secret kid question" not in json.dumps(saved)


def test_guest_and_unknown_voices_are_not_saved(tmp_path: Path) -> None:
    async def go() -> None:
        brain, llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        await _say(brain, dev, conn, "t1", "adult turn", acct=ADULT_ACCT)
        before = len(llm.calls)
        guest_reply = await _say(brain, dev, conn, "t2", "that was wrong", acct=ADULT_ACCT, privacy_hint="guest")
        assert guest_reply.endswith(NOTHING_TO_SAVE_REPLY) and NOTED_REPLY not in guest_reply
        unk_reply = await _say(brain, dev, conn, "t3", "that was wrong", acct=None, voice_how="none")
        assert unk_reply.endswith(NOTHING_TO_SAVE_REPLY) and NOTED_REPLY not in unk_reply
        no_voice_reply = await _say(brain, dev, conn, "t4", "that was wrong", acct=ADULT_ACCT, voice_how="none")
        assert no_voice_reply.endswith(NOTHING_TO_SAVE_REPLY) and NOTED_REPLY not in no_voice_reply
        assert len(llm.calls) == before
        await brain.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []


def test_another_person_cannot_save_someone_elses_turn(tmp_path: Path) -> None:
    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen", accounts=(ADULT_ACCT, OTHER_ADULT_ACCT))
        await _say(brain, dev, conn, "t1", "pats words", acct=ADULT_ACCT)
        reply = await _say(brain, dev, conn, "t2", "that was wrong", acct=OTHER_ADULT_ACCT)
        assert reply == NOTHING_TO_SAVE_REPLY
        await brain.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []


def test_private_and_off_the_record_never_saved_even_if_lua_allows(tmp_path: Path) -> None:
    always_allow = PolicySpec(engine="lua", source='function decide(f) return { mode="with_words", daily_limit=99 } end')

    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path, policy_specs={"mistake_capture": always_allow})
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")

        # 1. Previous turn is private -> refused.
        await _say(brain, dev, conn, "t1", "private secret", mode="private")
        assert await _say(brain, dev, conn, "t2", "that was wrong") == NOTHING_TO_SAVE_REPLY

        # 2. Previous turn is off the record -> refused.
        await _say(brain, dev, conn, "t3", "otr secret", mode="off_the_record")
        assert await _say(brain, dev, conn, "t4", "that was wrong") == NOTHING_TO_SAVE_REPLY

        # 3. Normal turn followed by mark spoken in private or off_the_record -> refused.
        await _say(brain, dev, conn, "t5", "normal after private", mode="normal")
        assert await _say(brain, dev, conn, "t6", "that was wrong", mode="private") == NOTHING_TO_SAVE_REPLY
        assert await _say(brain, dev, conn, "t7", "that was wrong", mode="off_the_record") == NOTHING_TO_SAVE_REPLY

        # 4. Normal turn in a tainted conversation (private turn still in history window) -> refused.
        assert await _say(brain, dev, conn, "t8", "that was wrong", mode="normal") == NOTHING_TO_SAVE_REPLY
        await brain.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []


def test_television_rule_blocks_marking(tmp_path: Path) -> None:
    async def go() -> None:
        brain, llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        await _say(brain, dev, conn, "t1", "real question", playing=False)
        before = len(llm.calls)
        # Playing + wake + unrecognized voice -> perhaps_the_tv is True -> must NOT mark.
        reply = await _say(brain, dev, conn, "t2", "that was wrong", playing=True, voice_how="none", turn_source="wake")
        assert reply.endswith(NOTHING_TO_SAVE_REPLY) and NOTED_REPLY not in reply
        assert len(llm.calls) == before
        # Also blocked when Lua tries to allow it.
        brain2, _llm2, _ = _wire_brain(
            tmp_path / "lua",
            policy_specs={"mistake_capture": PolicySpec(engine="lua", source='function decide(f) return { mode="with_words", daily_limit=10 } end')},
        )
        dev2, conn2 = await _connect_and_identify(brain2, "sat-kitchen")
        await _say(brain2, dev2, conn2, "t1", "real question", playing=False)
        reply2 = await _say(brain2, dev2, conn2, "t2", "that was wrong", playing=True, voice_how="none", turn_source="followup")
        assert reply2.endswith(NOTHING_TO_SAVE_REPLY) and NOTED_REPLY not in reply2
        await brain.shutdown()
        await brain2.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []
    assert _saved_moments(tmp_path / "lua") == []


def test_addressed_check_gates_mark_and_saves_ignored_turn(tmp_path: Path) -> None:
    async def go() -> None:
        noul = ScriptedNoul({"background chatter": 0.01, "that was wrong": 0.01, "you didn't hear me right": 0.95})
        brain, llm, _ = _wire_brain(
            tmp_path,
            noul=noul,
            decisions={"router": "local", "addressed": "on", "addressed_wake_threshold": 0.2, "local": {"url": "http://127.0.0.1:9999", "model": "m"}},
        )
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        # Turn 1 is ignored by the addressed check.
        ignored_reply = await _say(brain, dev, conn, "t1", "background chatter")
        assert ignored_reply == ""
        before = len(llm.calls)
        # Unaddressed "that was wrong" must be ignored and save nothing.
        assert await _say(brain, dev, conn, "t2", "that was wrong") == ""
        assert _saved_moments(tmp_path) == []
        # Addressed mark saves the ignored turn before it (NOT the ignored mark).
        assert await _say(brain, dev, conn, "t3", "you didn't hear me right") == NOTED_REPLY
        assert len(llm.calls) == before
        await brain.shutdown()

    asyncio.run(go())
    [saved] = _saved_moments(tmp_path)
    assert saved["turns"][-1]["outcome"] == "ignored"
    assert saved["turns"][-1]["heard"] == "background chatter"


def test_dropped_cancelled_turn_can_be_marked(tmp_path: Path) -> None:
    class FailingLLM:
        def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
            del messages, tools, cancel
            raise RuntimeError("boom")

    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        brain._local_llm = FailingLLM()  # type: ignore[assignment]
        with pytest.raises(BrainError):
            await _say(brain, dev, conn, "t1", "dropped utterance")
        assert await _say(brain, dev, conn, "t2", "that was wrong") == NOTED_REPLY
        await brain.shutdown()

    asyncio.run(go())
    [saved] = _saved_moments(tmp_path)
    assert saved["turns"][-1]["outcome"] == "error"
    assert saved["turns"][-1]["heard"] == "dropped utterance"


def test_another_device_and_too_late_boundaries(tmp_path: Path) -> None:
    async def go() -> None:
        brain, _llm, clk = _wire_brain(tmp_path)
        dev_k, conn_k = await _connect_and_identify(brain, "sat-kitchen", room="kitchen")
        dev_h, conn_h = await _connect_and_identify(brain, "sat-hall", room="hall")

        await _say(brain, dev_k, conn_k, "t1", "kitchen utterance")
        # Another device cannot mark kitchen's turn.
        assert await _say(brain, dev_h, conn_h, "t2", "that was wrong") == NOTHING_TO_SAVE_REPLY

        # Just under 3 minutes (179s): saves!
        clk.advance(179.0)
        assert await _say(brain, dev_k, conn_k, "t3", "that was wrong") == NOTED_REPLY

        # Past 3 minutes (181s): refused!
        await _say(brain, dev_k, conn_k, "t4", "older kitchen utterance")
        clk.advance(181.0)
        assert await _say(brain, dev_k, conn_k, "t5", "that was wrong") == NOTHING_TO_SAVE_REPLY
        await brain.shutdown()

    asyncio.run(go())
    assert len(_saved_moments(tmp_path)) == 1


def test_place_is_recorded_and_cross_place_does_not_match(tmp_path: Path) -> None:
    places = {"home": {}, "cabin": {}}
    devices = [
        {
            "device_id": "sat-home",
            "token_sha256": _tok("sat-home"),
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "place": "home",
            "attested_accounts": {ADULT_ACCT: {"person": "Pat", "ceiling": "adult"}},
        },
        {
            "device_id": "sat-cabin",
            "token_sha256": _tok("sat-cabin"),
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "place": "cabin",
            "attested_accounts": {ADULT_ACCT: {"person": "Pat", "ceiling": "adult"}},
        },
    ]

    async def go() -> None:
        brain, _llm, clk = _wire_brain(tmp_path, places=places, devices=devices)
        dev, conn = await _connect_and_identify(brain, "sat-cabin", room="porch")
        await _say(brain, dev, conn, "t1", "cabin request")
        assert await _say(brain, dev, conn, "t2", "that was wrong") == NOTED_REPLY
        # A turn recorded under another place must never match a cabin mark.
        brain._marked_moments.record(RecentTurn(
            ts=clk.now.isoformat(), at=clk.mono, place="home", device_id="sat-cabin", room="porch",
            person="Pat", mode="normal", heard="other place words", reply="ok", tools=(), via="direct",
            outcome="complete", addressed=None, tainted=False,
            voice_known=True, may_leave_house=True, satellite="room_speaker", turn_input="wake",
        ))
        assert await _say(brain, dev, conn, "t3", "that was wrong") == NOTHING_TO_SAVE_REPLY
        await brain.shutdown()

    asyncio.run(go())
    [saved] = _saved_moments(tmp_path)
    assert saved["place"] == "cabin" and saved["room"] == "porch"
    assert saved["turns"][-1]["heard"] == "cabin request"


def test_lua_override_and_fail_closed_and_daily_limit(tmp_path: Path) -> None:
    limit_two = PolicySpec(
        engine="lua",
        source='function decide(f) if f.count_today >= 2 then return { mode="none", daily_limit=2 } end return { mode="with_words", daily_limit=2 } end',
    )

    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path / "lim", policy_specs={"mistake_capture": limit_two})
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        await _say(brain, dev, conn, "t1", "one")
        assert await _say(brain, dev, conn, "m1", "that was wrong") == NOTED_REPLY  # 1/2
        await _say(brain, dev, conn, "t2", "two")
        assert await _say(brain, dev, conn, "m2", "that was wrong") == NOTED_REPLY  # 2/2 (just under limit before call)
        await _say(brain, dev, conn, "t3", "three")
        assert await _say(brain, dev, conn, "m3", "that was wrong") == NOTHING_TO_SAVE_REPLY  # past limit
        await brain.shutdown()

        # Broken Lua script fails closed (nothing saved).
        broken = PolicySpec(engine="lua", source='function decide(f) error("broken") end')
        brain_b, _llm_b, _ = _wire_brain(tmp_path / "bad", policy_specs={"mistake_capture": broken})
        dev_b, conn_b = await _connect_and_identify(brain_b, "sat-kitchen")
        await _say(brain_b, dev_b, conn_b, "t1", "one")
        assert await _say(brain_b, dev_b, conn_b, "m1", "that was wrong") == NOTHING_TO_SAVE_REPLY
        await brain_b.shutdown()

    asyncio.run(go())
    assert len(_saved_moments(tmp_path / "lim")) == 2
    assert _saved_moments(tmp_path / "bad") == []


# ------------------------------------------------------------------ retention, caps, symlinks

def test_caps_and_30_day_expiry_and_symlink_safety(tmp_path: Path) -> None:
    clk = Clock()
    mm = MarkedMoments(tmp_path / "state", keep_days=30, max_files=2, max_bytes=2000, now=lambda: clk.now, mono=lambda: clk.mono, code="abc1234")
    scenes = tmp_path / "state" / "local-scenes"
    scenes.mkdir(mode=0o700, parents=True)

    def push(heard: str, *, place: str = "home", mode: str = "normal", guest: bool = False, voice_known: bool = True) -> None:
        mm.record(RecentTurn(
            ts=clk.now.isoformat(), at=clk.mono, place=place, device_id="d1", room="kitchen",
            person="Pat", mode=mode, heard=heard, reply="ok", tools=(), via="direct",
            outcome="complete", addressed=None, tainted=False,
            voice_known=voice_known, may_leave_house=True, satellite="room_speaker", turn_input="wake", guest=guest,
        ))

    def _save() -> str | None:
        return mm.save(
            device_id="d1", place="home", room="kitchen", person="Pat", role="adult", note="",
            include_words=True, daily_limit=20, satellite="room_speaker", may_leave_house=True,
        )

    push("first")
    id1 = _save()
    assert id1 is not None
    (scenes / f"{id1}.yaml").write_text("scene: 1\n")

    clk.advance(10)
    push("second")
    id2 = _save()
    assert id2 is not None
    assert len(list(mm.directory.glob("*.json"))) == 2  # at max_files=2

    clk.advance(10)
    push("third")
    id3 = _save()
    assert id3 is not None
    assert not (mm.directory / f"{id1}.json").exists()
    assert not (scenes / f"{id1}.yaml").exists()
    assert len(list(mm.directory.glob("*.json"))) == 2

    # Symlink inside marked-moments is ignored (never read or deleted).
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"person": "Pat", "ts": clk.now.isoformat(), "note": "keep"}))
    link = mm.directory / "aaaaaaaaaaaa.json"
    os.symlink(outside, link)
    clk.advance(31 * 86400)
    mm.prune()
    assert not (mm.directory / f"{id2}.json").exists()
    assert not (mm.directory / f"{id3}.json").exists()
    assert outside.exists()

    # Byte cap: just under the exact serialized record size is rejected; exact size fits.
    probe = MarkedMoments(tmp_path / "probe", max_files=10, max_bytes=10_000, now=lambda: clk.now, mono=lambda: clk.mono, code="abc1234")
    probe.record(RecentTurn(
        ts=clk.now.isoformat(), at=clk.mono, place="home", device_id="d1", room="kitchen",
        person="Pat", mode="normal", heard="hi", reply="ok", tools=(), via="direct",
        outcome="complete", addressed=None, tainted=False,
        voice_known=True, may_leave_house=True, satellite="room_speaker", turn_input="wake",
    ))
    pid = probe.save(
        device_id="d1", place="home", room="kitchen", person="Pat", role="adult", note="",
        include_words=True, daily_limit=20, satellite="room_speaker", may_leave_house=True,
    )
    assert pid is not None
    exact_size = (probe.directory / f"{pid}.json").stat().st_size

    too_small = MarkedMoments(tmp_path / "tiny1", max_files=10, max_bytes=exact_size - 1, now=lambda: clk.now, mono=lambda: clk.mono, code="abc1234")
    too_small.record(RecentTurn(
        ts=clk.now.isoformat(), at=clk.mono, place="home", device_id="d1", room="kitchen",
        person="Pat", mode="normal", heard="hi", reply="ok", tools=(), via="direct",
        outcome="complete", addressed=None, tainted=False,
        voice_known=True, may_leave_house=True, satellite="room_speaker", turn_input="wake",
    ))
    assert too_small.save(
        device_id="d1", place="home", room="kitchen", person="Pat", role="adult", note="",
        include_words=True, daily_limit=20, satellite="room_speaker", may_leave_house=True,
    ) is None

    just_fits = MarkedMoments(tmp_path / "tiny2", max_files=10, max_bytes=exact_size, now=lambda: clk.now, mono=lambda: clk.mono, code="abc1234")
    just_fits.record(RecentTurn(
        ts=clk.now.isoformat(), at=clk.mono, place="home", device_id="d1", room="kitchen",
        person="Pat", mode="normal", heard="hi", reply="ok", tools=(), via="direct",
        outcome="complete", addressed=None, tainted=False,
        voice_known=True, may_leave_house=True, satellite="room_speaker", turn_input="wake",
    ))
    assert just_fits.save(
        device_id="d1", place="home", room="kitchen", person="Pat", role="adult", note="",
        include_words=True, daily_limit=20, satellite="room_speaker", may_leave_house=True,
    ) is not None


# ------------------------------------------------------------------ forget & admin delete_record

def test_forget_removes_matching_moments_and_scenes(tmp_path: Path) -> None:
    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        await _say(brain, dev, conn, "t1", "my bicycle is blue")
        assert await _say(brain, dev, conn, "m1", "that was wrong") == NOTED_REPLY
        # On a separate device so the second moment does not include t1 as prior context.
        dev_h, conn_h = await _connect_and_identify(brain, "sat-hall", room="hall")
        await _say(brain, dev_h, conn_h, "t2", "unrelated sunny weather")
        assert await _say(brain, dev_h, conn_h, "m2", "that was wrong") == NOTED_REPLY

        moments = _saved_moments(tmp_path)
        assert len(moments) == 2
        bike = next(x for x in moments if "bicycle" in json.dumps(x))
        other = next(x for x in moments if "bicycle" not in json.dumps(x))
        scenes = tmp_path / "state" / "local-scenes"
        scenes.mkdir(mode=0o700, parents=True)
        (scenes / f"{bike['id']}.yaml").write_text("name: bike\n")
        (scenes / f"{other['id']}.yaml").write_text("name: other\n")

        ask_reply = await _say(brain, dev, conn, "f1", "forget what I said about bicycle")
        assert "forget" in ask_reply.lower()
        done_reply = await _say(brain, dev, conn, "f2", "yes")
        assert "forgotten" in done_reply.lower()

        assert not (tmp_path / "state" / "marked-moments" / f"{bike['id']}.json").exists()
        assert not (scenes / f"{bike['id']}.yaml").exists()
        assert (tmp_path / "state" / "marked-moments" / f"{other['id']}.json").exists()
        assert (scenes / f"{other['id']}.yaml").exists()
        await brain.shutdown()

    asyncio.run(go())


def test_admin_delete_record_removes_moments_and_scenes_only(tmp_path: Path) -> None:
    from household_admin.live import RealLive

    state = tmp_path / "state"
    req_dir = state / "request-log"
    mm_dir = state / "marked-moments"
    sc_dir = state / "local-scenes"
    for d in (req_dir, mm_dir, sc_dir):
        d.mkdir(mode=0o700, parents=True)
    (req_dir / "requests-2027-01-15.jsonl").write_text("{}\n")
    (req_dir / "keep.txt").write_text("keep")
    (mm_dir / "0123456789ab.json").write_text("{}")
    (mm_dir / "keep.txt").write_text("keep")
    (sc_dir / "0123456789ab.yaml").write_text("name: s\n")
    (sc_dir / "keep.txt").write_text("keep")

    cfg = SimpleNamespace(state_dir=state)
    ws = SimpleNamespace(current=lambda: SimpleNamespace(cfg=cfg))
    live = RealLive(ws, core=("127.0.0.1", 8765))  # type: ignore[arg-type]
    assert live.delete_activity() == 1
    assert [p.name for p in req_dir.iterdir()] == ["keep.txt"]
    assert [p.name for p in mm_dir.iterdir()] == ["keep.txt"]
    assert [p.name for p in sc_dir.iterdir()] == ["keep.txt"]


# ------------------------------------------------------------------ round 2: P1/P2 & surviving mutants

def test_stranger_words_on_pats_account_are_never_saved(tmp_path: Path) -> None:
    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        # Unrecognized voice speaks on Pat's account.
        await _say(brain, dev, conn, "t1", "stranger words", acct=ADULT_ACCT, voice_how="none")
        # Pat (recognized) says "that was wrong" -> must NOT save stranger's words!
        assert await _say(brain, dev, conn, "t2", "that was wrong", acct=ADULT_ACCT, voice_how="voice") == NOTHING_TO_SAVE_REPLY
        await brain.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []


def test_context_loop_blocks_private_guest_other_place_and_unknown_voice(tmp_path: Path) -> None:
    clk = Clock()
    for label, bad_kwargs in (
        ("private", {"mode": "private"}),
        ("guest", {"guest": True}),
        ("other_place", {"place": "cabin"}),
        ("unknown_voice", {"voice_known": False}),
    ):
        mm = MarkedMoments(tmp_path / label, now=lambda: clk.now, mono=lambda: clk.mono, code="abc1234")
        mm.record(RecentTurn(
            ts=clk.now.isoformat(), at=clk.mono,
            place=str(bad_kwargs.get("place", "home")),
            device_id="d1", room="kitchen", person="Pat",
            mode=str(bad_kwargs.get("mode", "normal")),
            heard="excluded earlier", reply="ok", tools=(), via="direct",
            outcome="complete", addressed=None, tainted=False,
            voice_known=bool(bad_kwargs.get("voice_known", True)),
            may_leave_house=True, satellite="room_speaker", turn_input="wake",
            guest=bool(bad_kwargs.get("guest", False)),
        ))
        mm.record(RecentTurn(
            ts=clk.now.isoformat(), at=clk.mono, place="home", device_id="d1", room="kitchen",
            person="Pat", mode="normal", heard="current turn", reply="ok", tools=(), via="direct",
            outcome="complete", addressed=None, tainted=False,
            voice_known=True, may_leave_house=True, satellite="room_speaker", turn_input="wake",
        ))
        mid = mm.save(
            device_id="d1", place="home", room="kitchen", person="Pat", role="adult", note="",
            include_words=True, daily_limit=20, satellite="room_speaker", may_leave_house=True,
        )
        assert mid is not None, label
        saved = json.loads((mm.directory / f"{mid}.json").read_text(encoding="utf-8"))
        assert [t["heard"] for t in saved["turns"]] == ["current turn"], f"{label} leaked prior turn"


def test_satellite_input_and_may_leave_house_recorded_from_policy(tmp_path: Path) -> None:
    local_only = PolicySpec(
        engine="lua",
        source='function decide(f) return { use_hosted=false, private_model_available=true, viewer_local=true, prompt_is_hosted=false, private_warning_kind="none" } end',
    )

    async def go() -> None:
        for sat, in_house, tsrc, want_inp in (
            ("room_speaker", True, "wake", "wake"),
            ("computer", True, "followup", "followup"),
            ("matrix_call", False, None, "call"),
            ("matrix_chat", False, None, "typed"),
        ):
            sdir = tmp_path / f"default-{sat}"
            brain, _llm, _ = _wire_brain(sdir)
            dev, conn = await _connect_and_identify(brain, "sat-kitchen", room="kitchen" if in_house else "!k:example.org", in_house=in_house, satellite_kind=sat)
            vh = "none" if sat == "matrix_chat" else "voice"
            # For matrix_chat, voice=None (typed chat has no voice).
            speaker = m.TurnSpeaker(account=ADULT_ACCT, voice=None) if sat == "matrix_chat" else m.TurnSpeaker(account=ADULT_ACCT, voice=m.SpeakerVoice(how=vh, alike=True))
            async for _ in brain.reply(conn=conn, device=dev, turn_id=f"t-{sat}", text=f"hello from {sat}", mode="normal", guest=False, child=False, speaker=speaker, turn_source=tsrc, playing=False):
                pass
            if sat == "matrix_chat":
                parts = [str(c) async for c in brain.reply(conn=conn, device=dev, turn_id=f"m-{sat}", text="that was wrong", mode="normal", guest=False, child=False, speaker=speaker, turn_source=None, playing=False)]
                assert "".join(parts) == NOTED_REPLY
            else:
                assert await _say(brain, dev, conn, f"m-{sat}", "that was wrong", turn_source="wake") == NOTED_REPLY
            await brain.shutdown()
            [newest] = _saved_moments(sdir)
            assert newest["satellite"] == sat
            assert newest["turns"][-1]["input"] == want_inp
            assert newest["turns"][-1]["voice_known"] is True
            assert newest["may_leave_house"] is True

        # Custom Lua policy keeping everyone local -> adult moment records may_leave_house=False.
        brain_l, _llm_l, _ = _wire_brain(tmp_path / "local", policy_specs={"model_route": local_only})
        dev_l, conn_l = await _connect_and_identify(brain_l, "sat-kitchen")
        await _say(brain_l, dev_l, conn_l, "tl1", "adult words")
        assert await _say(brain_l, dev_l, conn_l, "ml1", "that was wrong") == NOTED_REPLY
        await brain_l.shutdown()

    asyncio.run(go())
    [saved_local] = _saved_moments(tmp_path / "local")
    assert saved_local["may_leave_house"] is False


def test_followup_mark_passes_addressed_check_and_uncertain_saves_nothing(tmp_path: Path) -> None:
    async def go() -> None:
        # 1. Default mode ("log") with router returning low score -> refused!
        noul_low = ScriptedNoul({"that's wrong": 0.05})
        brain1, _llm1, _ = _wire_brain(
            tmp_path / "low",
            noul=noul_low,
            decisions={"router": "local", "addressed": "log", "addressed_followup_threshold": 0.30, "local": {"url": "http://127.0.0.1:9999", "model": "m"}},
        )
        dev1, conn1 = await _connect_and_identify(brain1, "sat-kitchen")
        await _say(brain1, dev1, conn1, "t1", "turn on the light", turn_source="wake")
        assert await _say(brain1, dev1, conn1, "m1", "that's wrong, you should have called me", turn_source="followup") == NOTHING_TO_SAVE_REPLY
        await brain1.shutdown()

        # 2. Default mode ("log") with NO router (uncertain) -> refused!
        brain2, _llm2, _ = _wire_brain(tmp_path / "norouter", decisions={"addressed": "log"})
        dev2, conn2 = await _connect_and_identify(brain2, "sat-kitchen")
        await _say(brain2, dev2, conn2, "t1", "turn on the light", turn_source="wake")
        assert await _say(brain2, dev2, conn2, "m1", "that's wrong, you should have called me", turn_source="followup") == NOTHING_TO_SAVE_REPLY
        await brain2.shutdown()

        # 3. Default mode ("log") with router returning high score -> saved!
        noul_high = ScriptedNoul({"that's wrong": 0.95})
        brain3, _llm3, _ = _wire_brain(
            tmp_path / "high",
            noul=noul_high,
            decisions={"router": "local", "addressed": "log", "addressed_followup_threshold": 0.30, "local": {"url": "http://127.0.0.1:9999", "model": "m"}},
        )
        dev3, conn3 = await _connect_and_identify(brain3, "sat-kitchen")
        await _say(brain3, dev3, conn3, "t1", "turn on the light", turn_source="wake")
        assert await _say(brain3, dev3, conn3, "m1", "that's wrong, you should have called me", turn_source="followup") == NOTED_REPLY
        await brain3.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path / "low") == []
    assert _saved_moments(tmp_path / "norouter") == []
    assert len(_saved_moments(tmp_path / "high")) == 1


def test_questions_game_appeal_beats_mark(tmp_path: Path) -> None:
    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen", room="kitchen")
        # Create an active game with a ruling against Pat so "that's wrong" is an appeal.
        from household.questions import TennisScore, _Game, _Ruling

        key = ("sat-kitchen", "kitchen")
        game = _Game(players=[ADULT_ACCT], touched=brain.questions._clock(), turn=ADULT_ACCT, solo=True, phase="playing")
        game.ruling = _Ruling(
            player=ADULT_ACCT, previous="Why is the sky blue?", said="Because it is blue.",
            fault="a statement", score=TennisScore(), used=set(), recent_moves=[], exchanges=0,
        )
        with brain.questions._lock:
            brain.questions._games[key] = game
        await _say(brain, dev, conn, "t1", "some previous line")
        reply = await _say(brain, dev, conn, "a1", "that's wrong")
        assert reply != NOTED_REPLY
        assert reply != NOTHING_TO_SAVE_REPLY
        await brain.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []


def test_forget_removes_note_only_moment_and_recent_ring_words(tmp_path: Path) -> None:
    async def go() -> None:
        brain, _llm, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen")
        await _say(brain, dev, conn, "t1", "check the weather")
        assert await _say(brain, dev, conn, "m1", "that was wrong, my dentist code is zephyr") == NOTED_REPLY
        [saved] = _saved_moments(tmp_path)
        scenes = tmp_path / "state" / "local-scenes"
        scenes.mkdir(mode=0o700, parents=True)
        (scenes / f"{saved['id']}.yaml").write_text("name: dentist\n")

        # "zephyr" exists ONLY in the moment's note (never in memory).
        ask_reply = await _say(brain, dev, conn, "f1", "forget what I said about zephyr")
        assert "forget" in ask_reply.lower()
        done_reply = await _say(brain, dev, conn, "f2", "yes")
        assert "forgotten" in done_reply.lower()
        assert not (tmp_path / "state" / "marked-moments" / f"{saved['id']}.json").exists()
        assert not (scenes / f"{saved['id']}.yaml").exists()

        # Mutant #9: forgetting drops matching turns from in-memory _recent ring so a later mark cannot re-save them.
        await _say(brain, dev, conn, "t2", "my secret code is marigold")
        ask2 = await _say(brain, dev, conn, "f3", "forget what I said about marigold")
        assert "forget" in ask2.lower()
        await _say(brain, dev, conn, "f4", "yes")
        assert await _say(brain, dev, conn, "m2", "that was wrong") == NOTHING_TO_SAVE_REPLY

        # Direct ring check: even when the deleted turn IS buf[-1], delete_matching drops it so save() returns None.
        clk_r = Clock()
        mm_r = MarkedMoments(tmp_path / "ring", now=lambda: clk_r.now, mono=lambda: clk_r.mono, code="abc1234")
        mm_r.record(RecentTurn(
            ts=clk_r.now.isoformat(), at=clk_r.mono, place="home", device_id="d1", room="kitchen",
            person="Pat", mode="normal", heard="my token is orchid", reply="ok", tools=(), via="direct",
            outcome="complete", addressed=None, tainted=False,
            voice_known=True, may_leave_house=True, satellite="room_speaker", turn_input="wake",
        ))
        mm_r.delete_matching({"Pat"}, {"orchid"})
        assert mm_r.save(
            device_id="d1", place="home", room="kitchen", person="Pat", role="adult", note="",
            include_words=True, daily_limit=20, satellite="room_speaker", may_leave_house=True,
        ) is None
        await brain.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path) == []


def test_private_read_aloud_refusing_zone_and_smoke_device_blocked(tmp_path: Path) -> None:
    async def go() -> None:
        brain, _llm, clk = _wire_brain(tmp_path / "smoke")
        dev = Device(device_id="sat-kitchen", shared=False, token_sha256=_tok("sat-kitchen"))
        conn = FakeConn(room="kitchen")
        conn.smoke = True
        await brain.on_connect(dev, conn)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=ADULT_ACCT, score=0.95, method="voice"))
        await _say(brain, dev, conn, "s1", "smoke turn")
        # Even if an eligible turn sits in the ring for this device, a smoke connection may never mark it.
        brain._marked_moments.record(RecentTurn(
            ts=clk.now.isoformat(), at=clk.mono, place="home", device_id="sat-kitchen", room="kitchen",
            person="Pat", mode="normal", heard="seeded eligible turn", reply="ok", tools=(), via="direct",
            outcome="complete", addressed=None, tainted=False,
            voice_known=True, may_leave_house=True, satellite="room_speaker", turn_input="wake",
        ))
        assert await _say(brain, dev, conn, "s2", "that was wrong") == NOTHING_TO_SAVE_REPLY
        await brain.shutdown()

        # Private read aloud (core_private_reply=True) / refusing zone (zone_can_store=False) record tainted=True.
        brain2, _llm2, _ = _wire_brain(tmp_path / "zone")
        dev2, conn2 = await _connect_and_identify(brain2, "sat-kitchen")
        # Force zone refusal via monkeypatch on memory policy.
        orig_can_store = brain2._memory_policy.can_store  # type: ignore[union-attr]
        brain2._memory_policy.can_store = lambda _ev: False  # type: ignore[union-attr,method-assign]
        await _say(brain2, dev2, conn2, "z1", "refused zone words")
        assert brain2._marked_moments._recent["sat-kitchen"][-1].tainted is True
        assert brain2._marked_moments._recent["sat-kitchen"][-1].heard == ""
        assert await _say(brain2, dev2, conn2, "z2", "that was wrong") == NOTHING_TO_SAVE_REPLY
        brain2._memory_policy.can_store = orig_can_store  # type: ignore[union-attr,method-assign]
        await brain2.shutdown()

    asyncio.run(go())
    assert _saved_moments(tmp_path / "smoke") == []
    assert _saved_moments(tmp_path / "zone") == []


# ------------------------------------------------------------------ what a problem report may take from a moment

@pytest.mark.parametrize(("account", "goes"), [(ADULT_ACCT, True), (TEEN_ACCT, False)])
def test_a_problem_report_takes_only_an_adults_words(tmp_path: Path, account: str, goes: bool) -> None:
    from onmysayso_infra import problem_report
    from onmysayso_infra.ssh_transport import RunResult

    async def go() -> None:
        brain, _, _ = _wire_brain(tmp_path)
        dev, conn = await _connect_and_identify(brain, "sat-kitchen", accounts=(ADULT_ACCT, TEEN_ACCT))
        await _say(brain, dev, conn, "t1", "how do I ask my crush out", acct=account)
        assert await _say(brain, dev, conn, "t2", "that was wrong", acct=account) == NOTED_REPLY
        await brain.shutdown()

    asyncio.run(go())
    (tmp_path / "household.json").write_text(json.dumps({"state_dir": str(tmp_path / "state")}))
    parser = argparse.ArgumentParser()
    problem_report.add_parser(parser.add_subparsers())
    args = parser.parse_args(["report", "--no-journal", "--level", "household-words", "--moment", "last",
                              "--include-spoken-words", "--household", str(tmp_path / "household.json"),
                              "--site", str(tmp_path / "no-site.toml")])
    text = problem_report.build(args, root=CORE_DIR.parent, runner=lambda argv, timeout: RunResult(1, ""))
    assert ("how do I ask my crush out" in text) is goes
    assert ("chosen moment: withheld" in text) is not goes
    assert ("room_speaker" in text) is goes
