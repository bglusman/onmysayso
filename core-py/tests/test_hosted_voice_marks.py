"""``reply.text.stays_home``: a hosted voice says everything except what the core marks as staying home.

Through the real endpoint; only the model is a script.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_rig import Call
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.access import Cap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from household.brain import CANNOT_KEEP_HOME, HouseholdBrain
from household.config import parse_config
from household.decisions import HostedVoiceFacts, decide, unwrap_decision
from household.programs import STARTED
from household.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus
from household.timers import UNHEARD_S, DeviceTimers, PersistentTimerScheduler
from test_context_private import ALICE, SECRET, House, ScriptedModel, say
from test_everyday_skills_together import KAEL, _Conn
from test_gateway_ws import _WSSession as _GatewaySession
from test_privacy_split import Decider
from test_privacy_split import House as PrivacyHouse
from test_background_programs import prog, run
from test_open_question import ACCT_ADULT, HAMMETT_ASK, HAMMETT_Q
from test_open_question import _Conn as _OpenConn
from test_open_question import _house as _open_house
from web_client.server import KeptHomeText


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
        seen.extend((x["delta"], x.get("stays_home") is True) for x in msgs if isinstance(x, dict) and x["type"] == "reply.text")
        return msgs

    s.until = watched  # type: ignore[method-assign]
    try:
        await say(s, text, hint, account=account)
    finally:
        s.until = until  # type: ignore[method-assign]
    assert seen, "the turn had a reply"
    return seen


KEEP = "keep this at home: "


@pytest.mark.parametrize("text,hint", [
    ("hello there", None), ("just for me, hello there", None), ("off the record, hello there", None), ("hello there", "guest"),
])
def test_what_need_not_stay_home_is_not_marked(tmp_path: Path, text: str, hint: str | None) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert not any(await marks(s, text, hint))

    house.run(case)


def test_saying_that_it_cannot_keep_something_at_home_is_marked(tmp_path: Path) -> None:
    house = House(tmp_path)  # no local decision model

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            said = await lines(s, KEEP + "hello there")
            assert [(CANNOT_KEEP_HOME in piece, marked) for piece, marked in said] == [(True, True)]

    house.run(case)


class _AtHome:
    """A house with a local decision model and a chat model that may read what is private: it can keep things at home."""

    def __init__(self, tmp_path: Path) -> None:
        self.house = PrivacyHouse(tmp_path)
        self.local = self.house.brain._local_llm = _SetsTimers("local")

    def run(self, case: Any) -> None:
        async def main() -> None:
            await self.house.brain.startup()
            try:
                async with _WSSession(self.house.app) as s:
                    assert (await s.hello("hh-alice", "alice-secret-token"))["type"] == "hello.ok"  # type: ignore[index]
                    await case(s)
            finally:
                await self.house.brain.shutdown()

        asyncio.run(main())


def test_a_turn_kept_at_home_and_every_later_one_is_marked(tmp_path: Path) -> None:
    house = _AtHome(tmp_path)

    async def case(s: _WSSession) -> None:
        assert not any(await marks(s, "hello there")), "positive control"
        assert all(await marks(s, KEEP + "hello there"))
        async with _WSSession(house.house.app) as again:
            await again.hello("hh-alice", "alice-secret-token")
            assert all(await marks(again, KEEP + "what about " + SECRET))

    house.run(case)


def test_what_follows_a_kept_turn_in_a_house_that_can_keep_it_is_marked(tmp_path: Path) -> None:
    async def case(s: _WSSession) -> None:
        assert not any(await marks(s, "hello there")), "positive control"
        assert all(await marks(s, KEEP + "hello there"))
        assert all(await marks(s, "hello again"))

    _AtHome(tmp_path).run(case)


def test_a_reply_made_from_something_kept_out_of_hosted_models_is_marked(tmp_path: Path) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, SECRET, "private")
            assert all(await marks(s, "what did I just say"))
            assert SECRET in house.local.turns[-1][0], "positive control: this turn's prompt carries the private one"

    house.run(case)


@pytest.mark.parametrize("hint", ["private", "off_the_record"])
def test_a_client_set_to_private_or_off_the_record_is_marked(tmp_path: Path, hint: str) -> None:
    house = House(tmp_path)

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert all(await marks(s, "hello there", hint))

    house.run(case)


# ------------------------------------------------------------------ policy ``hosted_voice``

def _script(tmp_path: Path, lua: str) -> dict[str, Any]:
    (tmp_path / "hv.lua").write_text(lua, encoding="utf-8")
    return {"dir": str(tmp_path), "decisions": {"hosted_voice": {"engine": "lua", "file": "hv.lua"}}}


NEVER = "function decide(facts)\n    return { allowed = false }\nend\n"
NOT_NOTICES = 'function decide(facts)\n    if facts.notice then\n        return { allowed = false }\n    end\n    return delegate("builtin", facts)\nend\n'


def test_the_built_in_answer_of_hosted_voice_is_yes() -> None:
    for guest in (True, False):
        assert unwrap_decision(decide("hosted_voice", HostedVoiceFacts(caps=0, guest=guest, notice=False))).allowed


@pytest.mark.parametrize("lua", [NEVER, "function decide(facts)\n    return { allowed = 'yes' }\nend\n"])
def test_a_household_that_says_no_or_a_broken_script_marks_everything(tmp_path: Path, lua: str) -> None:
    house = House(tmp_path, policy=_script(tmp_path, lua))

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert all(await marks(s, "hello there"))

    house.run(case)


# ------------------------------------------------------------------ what rings later

class _SetsTimers(ScriptedModel):
    """Also takes what the core adds when a request must end in a tool call."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **_kw: Any) -> Any:
        return super().chat(messages, tools, cancel=cancel)


def _timer_house(tmp_path: Path, said: str, **raw: Any) -> House:
    house = House(tmp_path, **raw)
    house.local = house.brain._local_llm = _SetsTimers("local")
    house.local.script[said] = ("set_timer", {"seconds": 1, "label": "pasta"})
    return house


async def _rung(s: _WSSession, said: str) -> dict[str, Any]:
    await say(s, said)
    return (await s.until("notify"))[-1]


@pytest.mark.parametrize("kept", [False, True])
def test_a_timer_set_in_a_conversation_kept_at_home_rings_there(tmp_path: Path, kept: bool) -> None:
    said = "start the countdown"
    house = _AtHome(tmp_path)
    house.local.script[said] = ("set_timer", {"seconds": 1, "label": "pasta"})

    async def case(s: _WSSession) -> None:
        await say(s, (KEEP if kept else "") + "hello there")  # the kept turn itself sets no timer
        note = await _rung(s, said)
        assert (note.get("stays_home") is True) is kept, note

    house.run(case)


@pytest.mark.parametrize("lua", [NEVER, NOT_NOTICES])
def test_a_household_can_keep_a_rung_timer_at_home(tmp_path: Path, lua: str) -> None:
    house = _timer_house(tmp_path, "start the countdown", policy=_script(tmp_path, lua))

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert (await _rung(s, "start the countdown")).get("stays_home") is True

    house.run(case)


class _Conn2:
    busy, caps = False, DECLARED

    def __init__(self) -> None:
        self.sent: list[m.Notify] = []

    async def send_msg(self, msg: m.Notify) -> None:
        self.sent.append(msg)


@pytest.mark.parametrize("kind", ["timer", "alarm", "reminder"])
@pytest.mark.parametrize("kept", [False, True])
def test_what_rings_or_is_listed_remembers_that_it_stays_home(tmp_path: Path, kind: str, kept: bool) -> None:
    async def case() -> None:
        conn = _Conn2()
        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
        await sched.register_connection("d1", conn, owner=lambda: "alice")
        made = DeviceTimers(sched, "d1", "alice")
        made.stays_home = kept
        if kind == "timer":
            eid = sched.set_timer("d1", 0, "pasta", owner="alice", stays_home=kept)
        else:
            got = made.set_alarm(time.time(), wall_time="06:30", label="pasta") if kind == "alarm" else \
                made.set_reminder(time.time(), wall_time="06:30", label="pasta")
            assert isinstance(got, int), got
            eid = got
        later = DeviceTimers(sched, "d1", "alice")
        if kind == "timer":
            later.remaining()
        else:
            later.entries(kind)
        assert later.read_kept is kept
        await sched._try_fire(eid)
        await sched.shutdown()
        assert conn.sent and (conn.sent[0].stays_home is True) is kept, conn.sent

    asyncio.run(case())


def test_a_reminder_told_afterwards_remembers_that_it_stays_home(tmp_path: Path) -> None:
    sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
    for label, kept in (("water the ferns", False), ("call the clinic", True)):
        eid = sched.set_entry("d1", kind="reminder", due_epoch=time.time() + 60, label=label, owner="alice", stays_home=kept)
        with sched._db:
            sched._db.execute("UPDATE timers SET unsaid = 1 WHERE id = ?", (eid,))
        later = DeviceTimers(sched, "d1", "alice")
        assert label in later.tell_unsaid()
        assert later.read_kept is kept


@pytest.mark.parametrize("kept", [False, True])
def test_a_sentence_brought_later_keeps_its_mark(tmp_path: Path, kept: bool) -> None:
    async def case() -> None:
        conn = _Conn2()
        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
        sched.start(asyncio.get_running_loop())
        await sched.register_connection("d1", conn, owner=lambda: "alice")
        sched.tell("d1", "alice", "It is done.", stays_home=kept)
        await asyncio.sleep(0.05)
        await sched.shutdown()
        assert [n.stays_home is True for n in conn.sent] == [kept]

    asyncio.run(case())


def test_a_client_that_did_not_say_it_has_a_hosted_voice_is_sent_no_mark(tmp_path: Path) -> None:
    said = "start the countdown"
    house = _timer_house(tmp_path, said, policy=_script(tmp_path, NEVER))

    async def case() -> None:
        async with _GatewaySession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert not any(await marks(s, "hello there"))
            assert (await _rung(s, said)).get("stays_home") is None

    house.run(case)


# ------------------------------------------------------------------ programs and announcements

class _Errand:
    """Announces something, from a program or as a plain announcement."""

    label, private_capable = "local:fake", True

    def __init__(self, call: tuple[str, dict[str, Any]]) -> None:
        self.call = call

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any) -> Any:
        if messages[-1]["role"] == "tool":
            yield "text", "Done."
        else:
            yield "tool_calls", [{"id": "c1", "name": self.call[0], "args": self.call[1]}]


PLAIN = ("announce", {"message": "dinner is ready", "target_scope": "room", "target": "office"})
PROGRAM = ("run_program", {"code": 'call("announce", {message="dinner is ready", target_scope="room", target="office"})\nprint("done")'})


@pytest.mark.parametrize("call", [PLAIN, PROGRAM])
@pytest.mark.parametrize("kept", [False, True])
def test_an_announcement_is_marked_when_it_was_to_stay_home(tmp_path: Path, call: tuple[str, dict[str, Any]], kept: bool) -> None:
    gateway = {"token_sha256": "a" * 64, "gateway": True, "ceiling": "unknown", "user": None}
    cfg = parse_config({
        "version": 1, "state_dir": str(tmp_path / "s"), "llm": {"url": "http://127.0.0.1:9", "model": "m"},
        "ha": {"url": "http://127.0.0.1:9", "token": "t", "dry_run": True}, "announce": {"mode": "ws_only"},
        "decisions": {"router": "gemini-decision-2"}, "programs": {"max_runtime_s": 3.0, "max_tool_calls": 10, "max_sleep_s": 1.0, "max_instructions": 100000},
        "devices": [{"device_id": "office", **gateway, "attested_accounts": {KAEL: {"person": "Kael", "ceiling": "adult"}}},
                    {"device_id": "phone", "token_sha256": "b" * 64, "ceiling": "adult", "user": "Rina"}]})

    async def case() -> None:
        brain = HouseholdBrain(cfg, decision_client=Decider(), local_decision_client=Decider())
        brain._local_llm, brain._llm_private_capable = _Errand(call), True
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
            if kept:  # the turn that says so acts on nothing itself
                async for _ in brain.reply(conn=phone, device=devices["phone"], turn_id="t0", text=KEEP + "hello there",
                                           mode="normal", guest=False, child=False):
                    pass
            said = [p async for p in brain.reply(conn=phone, device=devices["phone"], turn_id="t1", text="please do my errand",
                                                 mode="normal", guest=False, child=False)]
            await asyncio.wait_for(arrived.wait(), 10)
            notes = [x for x in office.sent if isinstance(x, m.Notify)]
            assert [n.stays_home is True for n in notes] == [kept], notes
            assert said and [isinstance(p, KeptHomeText) for p in said] == [kept] * len(said), said
        finally:
            await brain.shutdown()

    asyncio.run(case())


# ------------------------------------------------------------------ what a program reads after its turn

def _private_skill(*, private: bool) -> SkillRegistry:
    return SkillRegistry([Skill(
        name="diary", description="A record.", examples=("diary",), read_args=lambda _t: None,
        run=lambda _a, _c: SkillResult(SkillStatus.OK, "zqdiary", private=private), speak=lambda r: str(r.value),
        cap=Cap.LOCAL_ANSWER, direct_reply=False, changes=False, egress=False, allow_private=True, allow_guest=True,
        allow_child=True)])


def _declare_hosted_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    send = Call._send

    async def declaring(self: Call, obj: dict[str, Any]) -> None:
        if obj.get("type") == "hello":
            obj = obj | {"capabilities": obj["capabilities"] | DECLARED}
        await send(self, obj)

    monkeypatch.setattr(Call, "_send", declaring)


@pytest.mark.parametrize("private", [False, True])
def test_what_a_program_reads_after_its_turn_is_marked_when_it_is_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, private: bool,
) -> None:
    _declare_hosted_voice(monkeypatch)

    async def case(h: Any) -> None:
        h.brain._skills = _private_skill(private=private)
        assert await h.call.say("tell me later") == STARTED
        await h.tick(300)
        note = await h.heard()
        assert "zqdiary" in note["text"] and (note.get("stays_home") is True) is private, note

    run(tmp_path, {"tell me later": prog('sleep(300)\nprint(call("diary", {}))')}, case)


@pytest.mark.parametrize("private", [False, True])
def test_a_timer_set_after_a_private_record_was_read_rings_at_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, private: bool,
) -> None:
    _declare_hosted_voice(monkeypatch)

    async def case(h: Any) -> None:
        h.brain._skills = _private_skill(private=private)
        await h.call.say("set it")
        note = await h.heard(5.0)
        assert (note.get("stays_home") is True) is private, note

    code = 'call("diary", {})\ncall("set_timer", {seconds = 1, label = "pasta"})'
    run(tmp_path, {"set it": prog(code)}, case)


# ------------------------------------------------------------------ a device that is set to private

class _SetPrivate(_Conn2):
    def __init__(self, how: str) -> None:
        super().__init__()
        if how == "its settings":
            self.device = SimpleNamespace(default_mode="private")
        elif how == "its last turn":
            self.standing_mode = True


@pytest.mark.parametrize("how", ["not at all", "its settings", "its last turn"])
def test_what_reaches_a_device_set_to_private_is_marked(tmp_path: Path, how: str) -> None:
    async def case() -> None:
        conn = _SetPrivate(how)
        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
        sched.start(asyncio.get_running_loop())
        await sched.register_connection("d1", conn, owner=lambda: "alice", room="office")
        sched.tell("d1", "alice", "It is done.")
        ring = sched.set_entry("d1", kind="reminder", due_epoch=time.time(), label="call the clinic", owner="alice")
        await sched._try_fire(ring)
        sched.queue_room_announcement("d1", conn, "office", "Dinner.", asker_device_id="d2", asker_owner="bea", stays_home=False)
        for _ in range(200):
            if len(conn.sent) == 3:
                break
            await asyncio.sleep(0.01)
        await sched.shutdown()
        assert [n.stays_home is True for n in conn.sent] == [how != "not at all"] * 3, conn.sent

    asyncio.run(case())


# ------------------------------------------------------------------ once it has been in a conversation

def _owner(brain: Any) -> str:
    return brain.timers._db.execute("SELECT owner FROM timers WHERE label != '' ORDER BY id LIMIT 1").fetchone()[0]


@pytest.mark.parametrize("kept", [False, True])
def test_a_kept_name_in_the_prompt_of_a_new_conversation_marks_it(tmp_path: Path, kept: bool) -> None:
    house = _AtHome(tmp_path)
    house.local.script["start the countdown"] = ("set_timer", {"seconds": 600, "label": "zqlabel"})

    async def case(s: _WSSession) -> None:
        await say(s, "start the countdown")
        house.house.brain.timers._db.execute("UPDATE timers SET stays_home = ?", (int(kept),))
        async with _WSSession(house.house.app) as again:  # no conversation, and no tool reads the timer
            await again.hello("hh-alice", "alice-secret-token")
            assert await marks(again, "hello there") == [kept]
            assert "zqlabel" in house.local.turns[-1][0], "positive control: the prompt names it"

    house.run(case)


@pytest.mark.parametrize("kept", [False, True])
def test_what_follows_a_listing_of_something_kept_is_marked(tmp_path: Path, kept: bool) -> None:
    house = _AtHome(tmp_path)
    house.local.script["start the countdown"] = ("set_timer", {"seconds": 600, "label": "zqlabel"})
    house.local.script["what is running"] = ("list_timers", {})

    async def case(s: _WSSession) -> None:
        await say(s, "start the countdown")
        db = house.house.brain.timers._db
        db.execute("UPDATE timers SET stays_home = ?", (int(kept),))
        async with _WSSession(house.house.app) as again:
            await again.hello("hh-alice", "alice-secret-token")
            assert all(m is kept for m in await marks(again, "what is running"))
            db.execute("DELETE FROM timers")  # from here on only the conversation still holds it
            assert await marks(again, "say that again") == [kept]

    house.run(case)


@pytest.mark.parametrize("kept", [False, True])
def test_that_a_kept_reminder_was_not_heard_is_marked_like_the_reminder(tmp_path: Path, kept: bool) -> None:
    async def case() -> None:
        conn = _Conn2()
        sched = PersistentTimerScheduler(tmp_path / "t.sqlite", may_say_hosted=lambda: True)
        sched.start(asyncio.get_running_loop())
        await sched.register_connection("d1", conn, owner=lambda: "alice")
        due = time.time() + 3600
        tid = sched.set_entry("d1", kind="reminder", due_epoch=due, label="call the clinic", owner="alice",
                              target_owner="bea", stays_home=kept)
        sched._tell_unheard(tid, "d1", "alice", "bea", due=due, wall_time="", now=due + UNHEARD_S + 1, told=False)
        for _ in range(200):
            if conn.sent:
                break
            await asyncio.sleep(0.01)
        await sched.shutdown()
        assert [n.stays_home is True for n in conn.sent] == [kept], conn.sent

    asyncio.run(case())


@pytest.mark.parametrize("kept", [False, True])
def test_a_marked_question_brought_to_another_connection_marks_its_answer(tmp_path: Path, kept: bool) -> None:
    app, brain, _, _ = _open_house(tmp_path)

    class Speaks(_OpenConn):
        async def send(self, obj: dict[str, Any]) -> None:
            if obj.get("type") == "hello":
                obj = obj | {"capabilities": obj["capabilities"] | DECLARED}
            await super().send(obj)

        async def marked(self, text: str, **kw: Any) -> list[bool]:
            got: list[bool] = []
            recv = self.recv

            async def noting() -> dict[str, Any]:
                ev = await recv()
                if ev.get("type") == "reply.text":
                    got.append(ev.get("stays_home") is True)
                return ev

            self.recv = noting  # type: ignore[method-assign]
            await self.say(text, account=ACCT_ADULT, **kw)
            self.recv = recv  # type: ignore[method-assign]
            return got

    async def case() -> None:
        await brain.startup()
        try:
            first, second = Speaks(app), Speaks(app)
            await first.open(identify=ACCT_ADULT)
            await second.open(identify=ACCT_ADULT)
            brain._hosted_voice = lambda **_: not kept  # the household's choice for the question alone
            assert await first.marked(HAMMETT_ASK, turn_source="wake") == [kept]
            brain._hosted_voice = lambda **_: True
            assert await second.marked("Yes.", turn_source="followup", spoken_question=HAMMETT_Q) == [kept]
            await first.close()
            await second.close()
        finally:
            await brain.shutdown()

    asyncio.run(case())


@pytest.mark.parametrize("kept", [False, True])
def test_what_is_set_later_in_such_a_conversation_rings_at_home(tmp_path: Path, kept: bool) -> None:
    house = _AtHome(tmp_path)
    house.local.script["start the countdown"] = ("set_timer", {"seconds": 600, "label": "zqlabel"})
    house.local.script["what is running"] = ("list_timers", {})
    house.local.script["start another"] = ("set_timer", {"seconds": 1, "label": "pasta"})

    async def case(s: _WSSession) -> None:
        await say(s, "start the countdown")
        db = house.house.brain.timers._db
        db.execute("UPDATE timers SET stays_home = ?", (int(kept),))
        async with _WSSession(house.house.app) as again:
            await again.hello("hh-alice", "alice-secret-token")
            await say(again, "what is running")
            db.execute("DELETE FROM timers")
            note = await _rung(again, "start another")
            assert (note.get("stays_home") is True) is kept, note

    house.run(case)


@pytest.mark.parametrize("recalled", [False, True])
def test_what_is_set_in_a_turn_whose_prompt_holds_a_private_record_rings_at_home(tmp_path: Path, recalled: bool) -> None:
    house = House(tmp_path)
    said = f"start the countdown, {SECRET}" if recalled else "start the countdown"
    house.local.script[said] = ("set_timer", {"seconds": 600, "label": "pasta"})

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, SECRET, "private")
        async with _WSSession(house.app) as s:  # no conversation: the record can only come back from memory
            await s.hello("hh-alice", "tok")
            await say(s, said)
        assert (SECRET in house.local.turns[-1][0].split(said)[0]) is recalled, "positive control: what the prompt holds"
        assert [r[0] for r in house.brain.timers._db.execute("SELECT stays_home FROM timers")] == [int(recalled)]

    house.run(case)


@pytest.mark.parametrize("kept", [False, True])
def test_the_mark_holds_for_the_same_talker_at_another_access_level(tmp_path: Path, kept: bool) -> None:
    house = House(tmp_path)
    house.local.script["start the countdown"] = ("set_timer", {"seconds": 600, "label": "zqlabel"})
    house.local.script["what is running"] = ("list_timers", {})

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("gw", "tok", room="!r:example.org")
            await s.send({"type": "speaker.identify", "account": ALICE, "method": "voice", "score": 0.9})
            await s.recv()
            await say(s, "start the countdown", account=ALICE)
            db = house.brain.timers._db
            db.execute("UPDATE timers SET stays_home = ?", (int(kept),))
            await say(s, "what is running", account=ALICE)
            db.execute("DELETE FROM timers")
            assert await marks(s, "say that again", "restricted", account=ALICE) == [kept]
            assert len(next(iter(house.brain._sessions.values())).histories) == 2, "positive control: another history"

    house.run(case)


@pytest.mark.parametrize("recalled", [False, True])
def test_what_a_program_sets_after_such_a_turn_rings_at_home_too(tmp_path: Path, recalled: bool) -> None:
    house = House(tmp_path, turn_deadline_s=1.6)
    said = f"start the countdown, {SECRET}" if recalled else "start the countdown"
    house.local.script[said] = ("run_program", {"code": 'sleep(1)\ncall("set_timer", {seconds = 600, label = "pasta"})'})

    async def case() -> None:
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            await say(s, SECRET, "private")
        async with _WSSession(house.app) as s:
            await s.hello("hh-alice", "tok")
            assert STARTED in await say(s, said), "positive control: it goes on after its turn"
            db = house.brain.timers._db
            assert not db.execute("SELECT 1 FROM timers").fetchall()
            for _ in range(300):
                if rows := db.execute("SELECT stays_home FROM timers").fetchall():
                    break
                await asyncio.sleep(0.01)
            assert [r[0] for r in rows] == [int(recalled)]

    house.run(case)
