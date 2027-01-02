"""``reply.text.hosted_voice``: the core says which pieces of a reply may be spoken by a hosted voice, and no other piece may.

Through the real endpoint; only the model is a script.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m
from onmysayso_tools.list_skill import Device

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from household.brain import HouseholdBrain, _BrainAnnounceHost
from household.config import parse_config
from household.decisions import HostedVoiceFacts, decide, unwrap_decision
from household.timers import DeviceTimers, PersistentTimerScheduler
from test_context_private import ALICE, BOB, SECRET, TINA, House, ScriptedModel, join, say
from test_everyday_skills_together import KAEL, _Conn
from test_gateway_ws import _WSSession as _GatewaySession
from web_client.server import HostedVoiceText


class _WSSession(_GatewaySession):
    """A client that says in hello that it speaks with a hosted voice."""

    async def send(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "hello":
            payload = payload | {"capabilities": payload["capabilities"] | {m.SPEECH: [m.HOSTED_SPEECH]}}
        await super().send(payload)


DECLARED = {m.SPEECH: [m.HOSTED_SPEECH]}


async def marks(s: _WSSession, text: str, hint: str | None = None, *, account: str | None = None) -> list[bool]:
    """One turn: for each piece of the reply, whether it was marked."""
    return [marked for _, marked in await lines(s, text, hint, account=account)]


async def lines(s: _WSSession, text: str, hint: str | None = None, *, account: str | None = None) -> list[tuple[str, bool]]:
    """One turn: each piece of the reply, and whether it was marked."""
    seen: list[tuple[str, bool]] = []
    until = s.until

    async def watched(type_: str, *a, **k):
        msgs = await until(type_, *a, **k)
        seen.extend((x["delta"], x.get("hosted_voice") is True) for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")
        return msgs

    s.until = watched  # type: ignore[method-assign]
    try:
        await say(s, text, hint, account=account)
    finally:
        s.until = until  # type: ignore[method-assign]
    assert seen, "the turn had a reply"
    return seen


def test_an_ordinary_adult_turn_is_marked(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert all(await marks(s, "hello there"))

    house.run(case)


@pytest.mark.parametrize("text,hint", [
    ("hello there", "private"), ("hello there", "off_the_record"), ("hello there", "guest"),
    ("keep this private, hello there", None), ("off the record, hello there", None),
])
def test_a_private_off_the_record_or_guest_turn_is_not_marked(tmp_path: Path, text: str, hint: str | None) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert not any(await marks(s, text, hint))

    house.run(case)


@pytest.mark.parametrize("hint", ["private", "off_the_record"])
def test_a_normal_turn_whose_prompt_holds_private_content_is_not_marked(tmp_path: Path, hint: str) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, SECRET, hint)
            assert not any(await marks(s, "what did I just say"))
            assert SECRET in house.local.turns[-1][0], "positive control: this turn's prompt carries the private one"

    house.run(case)


def test_a_speaker_who_may_not_use_hosted_models_is_not_marked(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            assert all(await marks(s, "hello there", account=ALICE)), "positive control"
            assert not any(await marks(s, "hello there", "restricted", account=ALICE))

    house.run(case)


# ------------------------------------------------------------------ policy ``hosted_voice``

def _script(tmp_path: Path, lua: str) -> dict[str, Any]:
    (tmp_path / "hv.lua").write_text(lua, encoding="utf-8")
    return {"dir": str(tmp_path), "decisions": {"hosted_voice": {"engine": "lua", "file": "hv.lua"}}}


NEVER = "function decide(facts)\n    return { allowed = false }\nend\n"
NOT_NOTICES = 'function decide(facts)\n    if facts.notice then\n        return { allowed = false }\n    end\n    return delegate("builtin", facts)\nend\n'


def test_the_default_answer_of_hosted_voice_is_that_of_hosted_allowed() -> None:
    for said in (True, False):
        facts = HostedVoiceFacts(caps=0, guest=False, notice=False, hosted_allowed=said)
        assert unwrap_decision(decide("hosted_voice", facts)).allowed is said


@pytest.mark.parametrize("lua", [NEVER, "function decide(facts)\n    return { allowed = 'yes' }\nend\n"])
def test_a_household_that_says_no_or_a_broken_script_marks_nothing(tmp_path: Path, lua: str) -> None:
    house = House(tmp_path, policy=_script(tmp_path, lua))

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert not any(await marks(s, "hello there"))

    house.run(case)


# ------------------------------------------------------------------ ``notify.hosted_voice``

class _SetsTimers(ScriptedModel):
    """Also takes what the core adds when a request must end in a tool call."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **_kw: Any) -> Any:
        return super().chat(messages, tools, cancel=cancel)


def _timer_house(tmp_path: Path, said: str, name: str = "", **raw: Any) -> House:
    house = House(tmp_path, **raw)
    house.local = house.brain._local_llm = _SetsTimers("local")
    house.local.script[said] = ("set_timer", {"seconds": 1, **({"label": name} if name else {})})
    return house


async def _rung(s: _WSSession, said: str) -> dict[str, Any]:
    await say(s, said)
    return (await s.until("notify"))[-1]


@pytest.mark.parametrize("name,marked", [("", True), ("pasta", False)])
def test_a_timer_is_marked_only_when_nobody_named_it(tmp_path: Path, name: str, marked: bool) -> None:
    said = "start the countdown"
    house = _timer_house(tmp_path, said, name)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            note = await _rung(s, said)
            assert (note.get("hosted_voice") is True) is marked, note

    house.run(case)


@pytest.mark.parametrize("lua", [NEVER, NOT_NOTICES])
def test_a_household_can_keep_a_rung_timer_at_home(tmp_path: Path, lua: str) -> None:
    house = _timer_house(tmp_path, "start the countdown", policy=_script(tmp_path, lua))

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert (await _rung(s, "start the countdown")).get("hosted_voice") is None

    house.run(case)


@pytest.mark.parametrize("kind,quiet,target,marked", [
    ("timer", False, "", True), ("timer", True, "", False), ("alarm", True, "", False), ("reminder", True, "", False),
    ("reminder", False, "alice", False),  # for somebody else: the household may let a child do that, and no row says so
])
def test_what_a_child_or_guest_set_rings_in_the_house_voice(tmp_path: Path, kind: str, quiet: bool, target: str, marked: bool) -> None:
    async def case() -> None:
        sent: list[m.Notify] = []

        class Conn:
            busy, caps = False, DECLARED

            async def send_msg(self, msg: m.Notify) -> None:
                sent.append(msg)

        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
        await sched.register_connection("d1", Conn(), owner=lambda: "alice")
        if kind == "timer":
            eid = sched.set_timer("d1", 0, owner="alice", quiet=quiet)
        else:
            eid = sched.set_entry("d1", kind=kind, due_epoch=time.time(), owner="alice", quiet=quiet, target_owner=target,
                                  wall_time="06:30" if kind == "alarm" else "")
        await sched._try_fire(eid)
        await sched.shutdown()
        assert sent and (sent[0].hosted_voice is True) is marked, sent

    asyncio.run(case())


# ------------------------------------------------------------------ lines that say somebody's words back

QUESTION = "Did Sam from school tell you about my diagnosis?"


@pytest.mark.parametrize("ask", ["continue the game", "carry on from where we were"])
def test_a_game_line_that_says_a_players_question_back_is_not_marked(tmp_path: Path, ask: str) -> None:
    """The second phrase reaches the model, which goes on with the game by its tool and may repeat what that returns."""
    house = House(tmp_path)
    house.local = house.brain._local_llm = _SetsTimers("local")
    house.local.script["carry on from where we were"] = ("questions_game", {"action": "resume"})
    assert house.brain._hosted_llm is None

    async def case() -> None:
        async with _WSSession(house.app) as a, _WSSession(house.app) as t:
            await join(a, ALICE)
            await join(t, TINA)
            await say(a, "Start the game of questions now", account=ALICE)
            await say(a, "Two on separate devices", account=ALICE)
            await say(t, "I am ready", account=TINA)
            await say(a, "Why do you ask?", account=ALICE)
            await say(t, QUESTION, account=TINA)
            assert all(await marks(a, "pause the game", account=ALICE)), "positive control: a line of the game itself"
            said = await lines(a, ask, account=ALICE)
            assert not any(marked for _, marked in said), said
            if ask == "continue the game":
                assert QUESTION in "".join(line for line, _ in said), "the house still hears the question"
            else:
                assert any(QUESTION in str(msg) for msg in house.local.turns[-1]), "positive control: the model got it"

    house.run(case)


def test_a_game_line_that_says_back_what_was_half_heard_is_not_marked(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as a, _WSSession(house.app) as t:
            await join(a, ALICE)
            await join(t, TINA)
            await say(a, "Start the game of questions now", account=ALICE)
            await say(a, "Two on separate devices", account=ALICE)
            await say(t, "I am ready", account=TINA)
            await say(a, "Why do you ask?", account=ALICE)
            await say(t, QUESTION, account=TINA)
            said = await lines(a, "my diagnosis", account=ALICE)
            assert "my diagnosis" in said[0][0] and not said[0][1], said

    house.run(case)


class _Repeats(ScriptedModel):
    """Says again what its prompt holds of the question."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **_kw: Any) -> Any:
        if messages[-1]["content"] != "what did you just say":
            return super().chat(messages, tools, cancel=cancel)
        return iter([("text", "You heard: " + (QUESTION if QUESTION in str(messages) else "nothing"))])


def test_a_later_reply_that_can_repeat_a_quoted_question_is_not_marked(tmp_path: Path) -> None:
    house = House(tmp_path)
    house.local = house.brain._local_llm = _Repeats("local")

    async def case() -> None:
        async with _WSSession(house.app) as a, _WSSession(house.app) as t:
            await join(a, ALICE)
            await join(t, TINA)
            await say(a, "Start the game of questions now", account=ALICE)
            await say(a, "Two on separate devices", account=ALICE)
            await say(t, "I am ready", account=TINA)
            await say(a, "Why do you ask?", account=ALICE)
            await say(t, QUESTION, account=TINA)
            await say(a, "pause the game", account=ALICE)
            await say(a, "continue the game", account=ALICE)
            await say(a, "stop the game", account=ALICE)
            said = await lines(a, "what did you just say", account=ALICE)
            assert said == [("You heard: " + QUESTION, False)], "the house hears it as before, in its own voice"
        assert any(text.startswith("Back to the game") and QUESTION in text for text, _, _ in house.rows()), "memory is as before"
        async with _WSSession(house.app) as again:
            await join(again, ALICE)
            assert not any(marked for _, marked in await lines(again, "what did you just say", account=ALICE)), "recalled"

    house.run(case)


# ------------------------------------------------------------------ what somebody else gave to remember

def test_what_was_kept_for_this_household_is_read_out_in_the_house_voice(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as a, _WSSession(house.app) as b:
            await join(a, ALICE)
            await join(b, BOB)
            await say(a, "remind Bob to water the ferns at 11 pm", account=ALICE)
            theirs = await lines(b, "what reminders do I have", account=BOB)
            assert "ferns" in theirs[0][0] and not any(marked for _, marked in theirs), theirs

    house.run(case)


def test_a_shared_list_is_read_out_in_the_house_voice(tmp_path: Path) -> None:
    house = House(tmp_path)
    house.brain._ha.todo_lists = lambda: [Device("Shopping", "todo", "todo.shopping")]
    house.brain._ha.todo_get_items = lambda *a, **k: [{"summary": "nappies", "uid": "1", "status": "needs_action"}]

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            said = await lines(s, "what's on the shopping list", account=ALICE)
            assert "nappies" in said[0][0] and not any(marked for _, marked in said), said

    house.run(case)


@pytest.mark.parametrize("setter,others", [("bob", True), ("alice", False)])
def test_telling_the_words_of_a_reminder_somebody_else_set_is_noted(tmp_path: Path, setter: str, others: bool) -> None:
    sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
    eid = sched.set_entry("d1", kind="reminder", due_epoch=time.time() + 60, label="water the ferns", owner=setter,
                          target_owner="alice" if others else "")
    with sched._db:
        sched._db.execute("UPDATE timers SET unsaid = 1 WHERE id = ?", (eid,))
    heard = threading.Event()
    assert "ferns" in DeviceTimers(sched, "d1", "alice", said_back=heard).tell_unsaid()
    assert heard.is_set() is others


# ------------------------------------------------------------------ only what is known public

@pytest.mark.parametrize("said,call,marked", [
    ("what is six times seven", ("calculator", {"expression": "6*7"}), True),
    ("what time is it over there", ("get_time", {}), True),
    ("look that up for me", ("web_search", {"query": "x"}), False),
    ("what did I ask you to keep", ("memory_search", {"query": "x"}), False),
])
def test_only_listed_tools_leave_a_reply_marked(tmp_path: Path, said: str, call: tuple[str, dict[str, Any]], marked: bool) -> None:
    house = House(tmp_path)
    house.local = house.brain._local_llm = _SetsTimers("local")
    house.local.script[said] = call

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            got = await lines(s, said, account=ALICE)
            assert (got[-1][1]) is marked, got
            after = await lines(s, "hello there", account=ALICE)
            if not marked:
                assert not any(x for _, x in after), "what can repeat it stays in the house too"

    house.run(case)


def test_a_reply_made_with_something_remembered_is_not_marked(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            await say(s, "remember that I like green tea", account=ALICE)
        async with _WSSession(house.app) as s:
            await join(s, ALICE)
            assert not any(await marks(s, "do I like green tea", account=ALICE))
            assert "green tea" in str(house.local.turns[-1]), "positive control: the prompt held it"

    house.run(case)


def test_a_client_that_did_not_say_it_has_a_hosted_voice_is_sent_no_mark(tmp_path: Path) -> None:
    house = _timer_house(tmp_path, "start the countdown")

    async def case() -> None:
        async with _GatewaySession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert not any(await marks(s, "hello there"))
            assert (await _rung(s, "start the countdown")).get("hosted_voice") is None

    house.run(case)


# ------------------------------------------------------------------ programs

class _Errand:
    """Reads a private list and announces it, from a program or as a plain announcement of fixed words."""

    label, private_capable = "local:fake", True

    def __init__(self, call: tuple[str, dict[str, Any]]) -> None:
        self.call = call

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any) -> Any:
        if messages[-1]["role"] == "tool":
            yield "text", "Done."
        else:
            yield "tool_calls", [{"id": "c1", "name": self.call[0], "args": self.call[1]}]


CODE = ('local a = call("lists", {action="read", list="Gifts"})\n'
        'call("announce", {message=a, target_scope="room", target="office"})\nprint("done")')
HARMLESS = 'call("announce", {message="dinner is ready", target_scope="room", target="office"})\nprint("done")'
PLAIN = ("announce", {"message": "dinner is ready", "target_scope": "room", "target": "office"})


@pytest.mark.parametrize("call,marked", [(("run_program", {"code": CODE}), False),
                                         (("run_program", {"code": HARMLESS}), False), (PLAIN, True)])
def test_nothing_a_program_announces_or_says_is_marked(tmp_path: Path, call: tuple[str, dict[str, Any]], marked: bool) -> None:
    gateway = {"token_sha256": "a" * 64, "gateway": True, "ceiling": "unknown", "user": None}
    cfg = parse_config({
        "version": 1, "state_dir": str(tmp_path / "s"), "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "token": "t", "dry_run": True}, "announce": {"mode": "ws_only"},
        "programs": {"max_runtime_s": 3.0, "max_tool_calls": 10, "max_sleep_s": 1.0, "max_instructions": 100000},
        "skills": {"lists": {"private": ["Gifts"]}},
        "devices": [{"device_id": "office", **gateway, "attested_accounts": {KAEL: {"person": "Kael", "ceiling": "adult"}}},
                    {"device_id": "phone", "token_sha256": "b" * 64, "ceiling": "adult", "user": "Rina"}]})

    async def case() -> None:
        brain = HouseholdBrain(cfg)
        brain._local_llm = _Errand(call)
        brain._ha.todo_lists = lambda: [Device("Gifts", "todo", "todo.gifts")]
        brain._ha.todo_get_items = lambda *a, **k: [{"summary": "surprise ring", "uid": "1", "status": "needs_action"}]
        await brain.startup()
        try:
            devices = {d.device_id: d for d in cfg.web_devices().values()}
            office, phone = _Conn("office"), _Conn("phone")
            office.caps = phone.caps = DECLARED
            arrived = asyncio.Event()

            def plays(notify_id: str) -> None:
                brain.timers.announcement_state("office", notify_id, "playing")
                arrived.set()

            office.plays = plays
            await brain.on_connect(devices["office"], office)
            await brain.on_speaker_message(devices["office"], office, m.SpeakerIdentify(KAEL, "voice", 0.9))
            await brain.on_connect(devices["phone"], phone)
            said = [p async for p in brain.reply(conn=phone, device=devices["phone"], turn_id="t1", text="please do my errand",
                                                 mode="normal", guest=False, child=False)]
            await asyncio.wait_for(arrived.wait(), 10)
            notes = [x for x in office.sent if isinstance(x, m.Notify)]
            assert [n.hosted_voice is True for n in notes] == [marked], notes
            assert [isinstance(p, HostedVoiceText) for p in said] == [marked] * len(said) and said, said
        finally:
            await brain.shutdown()

    asyncio.run(case())


@pytest.mark.parametrize("kind,label,wall,marked", [
    ("alarm", "", "06:30", True), ("alarm", "dentist", "06:30", True), ("alarm", "dentist", "", False),
    ("reminder", "", "", True), ("reminder", "take the pills", "", False),
])
def test_a_ring_is_marked_only_when_it_says_no_words_of_anybody(tmp_path: Path, kind: str, label: str, wall: str, marked: bool) -> None:
    async def case() -> None:
        sent: list[m.Notify] = []

        class Conn:
            busy, caps = False, DECLARED

            async def send_msg(self, msg: m.Notify) -> None:
                sent.append(msg)

        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
        await sched.register_connection("d1", Conn(), owner=lambda: "alice")
        eid = sched.set_entry("d1", kind=kind, due_epoch=time.time(), label=label, owner="alice", wall_time=wall)
        await sched._try_fire(eid)
        await sched.shutdown()
        assert sent and (sent[0].hosted_voice is True) is marked, sent

    asyncio.run(case())


@pytest.mark.parametrize("carried,may,marked", [(False, True, True), (True, True, False), (False, False, False)])
def test_words_carried_over_from_an_earlier_turn_are_not_marked(carried: bool, may: bool, marked: bool) -> None:
    got: list[bool] = []

    class Sched:
        def queue_room_announcement(self, *_a: Any, hosted_voice: bool, **_kw: Any) -> None:
            got.append(hosted_voice)

    host = _BrainAnnounceHost(**{f.name: None for f in dataclasses.fields(_BrainAnnounceHost)} | {"_scheduler": Sched(), "_may_share": lambda: may})
    host.queue_to("d", object(), "office", "dinner", carried=carried)
    assert got == [marked]
