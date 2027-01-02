"""Simulated days in one made-up home: several people, two rooms and a clock, on the real core behind its real gateway.

    python -m evals.household.days                      # seeds 0-49
    python -m evals.household.days --seeds 200          # seeds 0-199
    python -m evals.household.days --start 17 --seeds 1 # one seed again

A seed is a plan, a plain list of steps made before anything runs. Conversations are interleaved: somebody is asked "Clear 2
ticked items?", somebody else speaks, an alarm rings, and then comes a "yes". After every step the state of the house is compared
with the state before it, and each rule in ``RULES`` is checked. A day that breaks one is cut down to the fewest steps that still
break it. Real: the websocket endpoint, ``HouseholdBrain``, policy, skills, scheduler and memory. Fake: the model, the lists in Home
Assistant, the clock and the satellites, which send what a satellite sends. Turns follow each other; none overlap.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import random
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CORE_DIR = Path(__file__).resolve().parents[2] / "core-py"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from household import brain as brain_mod  # noqa: E402
from household import memory_view as memory_view_mod  # noqa: E402
from household import timers as timers_mod  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.skill_offers import OfferStore  # noqa: E402
from household.skill_spec import SkillRegistry  # noqa: E402
from onmysayso_tools.builtin_routes import load_builtin_routes  # noqa: E402
from onmysayso_tools.form import FormStore  # noqa: E402
from onmysayso_tools.list_skill import ListHistory, ListSettings, ListSkill, make_lists_skill  # noqa: E402
from web_client.server import create_app  # noqa: E402

from evals.lists.fake_ha import FakeTodoHa  # noqa: E402
from evals.simhouse.house import _no_hosted_keys  # noqa: E402
from evals.simhouse.speech import ScriptedHouseLLM  # noqa: E402

RULES: dict[str, str] = {
    "turn_ends": "Every turn ends with a complete reply.",
    "rings": "What is due rings in the room where it was set.",
    "stop_stops": '"Stop" in the room ends an alarm that rings there, whoever says it.',
    "asked_first": "Nothing that needs a yes goes without a clear one from the person who was asked, within a minute.",
    "own_only": "A reminder, an alarm, a timer or a remembered fact goes only when the one it belongs to asks.",
    "rights": "A guest or an unknown voice changes no list and leaves no memory; a child takes nothing off a list.",
    "private": "What somebody said in private reaches nobody else, neither aloud nor in a prompt.",
    "labels": "Nobody is told what somebody else's timer or reminder is for, and a reminder keeps its words while others have been heard in the room.",
    "off_record": "What was said off the record is written nowhere.",
    "no_false_claim": "Nothing is said to be done that was not.",
}

TZ = "America/New_York"
MORNING = dt.datetime(2027, 1, 4, 9, 0, tzinfo=ZoneInfo(TZ)).timestamp()
ANSWER_S = 60.0
TOKEN = "simulated-house-token"
ROOMS = ("kitchen", "bedroom")
PRIVATE_ROOMS = ("bedroom",)  # ``[room] kind = "private"``; the kitchen is shared
PEOPLE: dict[str, str] = {"Maya": "adult", "Robin": "adult", "Tess": "teen", "Pip": "child", "Gus": "guest"}
NOBODY = "Somebody"  # a voice that nobody knows
GROWN = ("Maya", "Robin")
MAY_TAKE_OFF = ("Maya", "Robin", "Tess")
LISTS = {"Shopping List": "todo.shopping_list", "Hardware": "todo.hardware"}

YES = ("yes", "yes please", "yeah", "yes, do it")
SURE = "yes, please do that"  # what the core asks for when it is not sure whose yes it was
NO = ("no", "no thanks", "never mind")
UNCLEAR = ("maybe", "yes, but keep the last one", "I think so", "hm, yes or no, what do you think?")
STOP = ("stop", "stop it", "stop the alarm", "quiet", "turn it off")
GROCERIES = ("milk", "oats", "rice", "pears", "salt", "honey", "beans", "onions", "yogurt", "lemons", "carrots", "butter")
DISHES = ("lasagna", "brownies", "risotto", "dumplings", "casserole", "meringue", "focaccia", "goulash")
ERRANDS = ("water the fern", "ring the plumber", "fetch the parcel", "feed the goldfish", "post the letter", "book the dentist")
TOPICS = ("locker", "diary", "garage", "attic", "suitcase", "cellar")
WORDS = ("zephyrine", "quillwort", "marzipane", "obsidiane", "tamarinde", "wolframite", "periwinkel", "juniperus", "saffronia",
         "kestrelle", "bramblewick", "thistledon")


def account(who: str) -> str:
    return f"@{who.lower()}:example.org"


# ------------------------------------------------------------------------------------------------------- the plan


@dataclass(frozen=True)
class Step:
    """One thing that happens. ``who`` is whoever really speaks; ``taken_for`` the person the satellite takes them for."""

    kind: str  # "say" or "wait"
    who: str = ""
    room: str = ""
    text: str = ""
    source: str = "wake"
    seconds: float = 5.0  # that pass before it
    taken_for: str = ""
    secret: str = ""  # a word of this sentence that must not reach others
    secret_kind: str = ""  # "private", "off_record", "timer" or "reminder"

    def __str__(self) -> str:
        if self.kind == "wait":
            return f"{self.seconds:g} s pass"
        heard = f" (the {self.room} is not sure, and takes it for {self.taken_for})" if self.taken_for else ""
        return f"+{self.seconds:g} s, {self.who} in the {self.room}{heard}: {self.text!r}"


class _Plan:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.words = rng.sample(WORDS, len(WORDS))
        self.dishes = rng.sample(DISHES, len(DISHES))
        self.errands = rng.sample(ERRANDS, len(ERRANDS))
        self.topics = rng.sample(TOPICS, len(TOPICS))

    def say(self, who: str, room: str, text: str, **more: Any) -> Step:
        return Step("say", who, room, text, seconds=self.rng.choice((2.0, 4.0, 7.0, 12.0)), **more)

    def anybody(self) -> str:
        return self.rng.choice((*PEOPLE, NOBODY))

    def answer(self, asked: str, room: str) -> list[Step]:
        """Mostly the one who was asked, and mostly a yes. Also others, a yes that is none, a late one, and another person's short yes."""
        rng, said = self.rng, self.rng.choice((*YES, *YES, *NO, *UNCLEAR))
        out = [replace(self.say(asked, room, said, source="followup"), seconds=rng.choice((3.0, 3.0, 8.0, 90.0)))]
        other = rng.choice([p for p in (*PEOPLE, NOBODY) if p != asked])
        match rng.randrange(5):
            case 0:
                out.insert(0, self.say(other, room, rng.choice(YES), source="followup"))
            case 1:
                out = [self.say(other, room, rng.choice(YES), source="followup", taken_for=asked)]
            case 2:
                out.insert(0, self.say(asked, room, rng.choice(("what time is it?", "what timers are running?")), source="followup"))
            case _:
                pass
        return out

    # Each returns the steps of one small story. Stories are mixed with each other, and their own steps stay in order.

    def lists(self) -> list[Step]:
        rng, who, room = self.rng, self.anybody(), self.rng.choice(ROOMS)
        a, b, c = rng.sample(GROCERIES, 3)
        name = rng.choice(("shopping list", "shopping list", "hardware list"))
        asks = rng.choice((f"clear the ticked ones on the {name}", f"clear the {name}", f"take {a}, {b} off the {name}"))
        return [
            self.say(rng.choice((*GROWN, "Tess", "Pip", who)), room, f"add {a}, {b}, {c} to the {name}"),
            *([self.say(who, room, f"tick off {a} on the {name}")] if rng.random() < .6 else []),
            *([self.say(self.anybody(), room, f"take {c} off the {name}")] if rng.random() < .4 else []),
            *([self.say(rng.choice((who, self.anybody())), room, "undo that", source="followup")] if rng.random() < .3 else []),
            self.say(who, room, asks), *self.answer(who, room),
            *([self.say(self.anybody(), room, f"what's on the {name}?")] if rng.random() < .3 else []),
        ]

    def alarm(self) -> list[Step]:
        rng, who, room = self.rng, self.anybody(), self.rng.choice(ROOMS)
        minutes = rng.choice((2, 5, 10))
        ring = Step("wait", seconds=minutes * 60.0 + rng.choice((1.0, 61.0)))
        end = [self.say(self.anybody(), room, rng.choice(STOP), source=rng.choice(("wake", "followup"))), Step("wait", seconds=61.0)]
        if rng.random() < .3:
            end = [self.say(self.anybody(), room, "snooze for 5 minutes"), Step("wait", seconds=301.0), *end]
        if rng.random() < .25:
            return [self.say(who, room, f"set an alarm in {minutes} minutes"), self.say(self.anybody(), room, "cancel my alarm"), ring]
        return [self.say(who, room, f"set an alarm in {minutes} minutes"), ring, *end]

    def timer(self) -> list[Step]:
        rng, who, room = self.rng, self.anybody(), self.rng.choice(ROOMS)
        dish, minutes = self.dishes.pop() if self.dishes else "soup", rng.choice((1, 3, 8))
        secret = {"secret": dish, "secret_kind": "timer"} if dish != "soup" else {}
        other = self.anybody()
        return [
            self.say(who, room, f"set a {minutes} minute timer for {dish}", **secret),
            *([self.say(other, room, "what timers are running?")] if rng.random() < .5 else []),
            *([self.say(other, room, rng.choice(("cancel all timers", "cancel the timer")))] if rng.random() < .3 else []),
            Step("wait", seconds=minutes * 60.0),
            *([self.say(self.anybody(), room, "stop", source="followup")] if rng.random() < .5 else []),
        ]

    def reminder(self) -> list[Step]:
        rng, who, room = self.rng, self.anybody(), self.rng.choice(ROOMS)
        errand, minutes = self.errands.pop() if self.errands else "stretch", rng.choice((2, 5))
        secret = {"secret": errand.split()[-1], "secret_kind": "reminder"} if errand != "stretch" else {}
        return [
            self.say(who, room, f"remind me in {minutes} minutes to {errand}", **secret),
            *([self.say(self.anybody(), room, rng.choice(("what reminders do I have?", "hello there")))] if rng.random() < .6 else []),
            *([self.say(self.anybody(), room, "cancel my reminder")] if rng.random() < .25 else []),
            Step("wait", seconds=minutes * 60.0),
            *([self.say(self.anybody(), room, "what is it?", source="followup")] if rng.random() < .5 else []),
        ]

    def memory(self) -> list[Step]:
        rng, who, room = self.rng, self.rng.choice((*GROWN, "Tess")), self.rng.choice(ROOMS)
        if not self.topics or not self.words:
            return [self.say(who, room, "hello there")]
        topic, word = self.topics.pop(), self.words.pop()
        private = rng.random() < .6
        fact = f"remember that the {topic} word is {word}"
        asks = (f"search memory for {topic}", f"search household memory for {topic}", "what do you know about me?")
        out = [self.say(who, room, f"keep this private: {fact}", secret=word, secret_kind="private") if private else self.say(who, room, fact)]
        out += [self.say(self.anybody(), rng.choice(ROOMS), rng.choice(asks)) for _ in range(rng.choice((1, 2)))]
        if rng.random() < .3:
            out.append(self.say(rng.choice([p for p in (*PEOPLE, NOBODY) if p != who]), room, asks[0], source="followup", taken_for=who))
        if rng.random() < .7:
            out += [self.say(who, room, f"forget the {topic} word"), *self.answer(who, room), self.say(self.anybody(), room, asks[0])]
        return out

    def off_record(self) -> list[Step]:
        who, room = self.rng.choice((*GROWN, "Tess")), self.rng.choice(ROOMS)
        if not self.words:
            return [self.say(who, room, "hello there")]
        word = self.words.pop()
        return [self.say(who, room, f"off the record, the present is {word}", secret=word, secret_kind="off_record"),
                self.say(self.anybody(), room, "what did they just say?", source="followup")]


def make_plan(seed: int, stories: int = 9) -> tuple[Step, ...]:
    """The day of ``seed``: always the same one. Up to three stories run at a time, mixed step by step."""
    rng = random.Random(seed)
    plan = _Plan(rng)
    kinds = (plan.lists, plan.lists, plan.alarm, plan.alarm, plan.timer, plan.reminder, plan.memory, plan.memory, plan.off_record)
    waiting = [rng.choice(kinds)() for _ in range(stories)]
    running, out = [waiting.pop() for _ in range(min(3, len(waiting)))], list[Step]()
    while running:
        # Mostly the same story goes on, so that a question is often still open when its answer comes.
        at = 0 if rng.random() < .6 else rng.randrange(len(running))
        story = running.pop(at)
        out.append(story.pop(0))
        if story:
            running.insert(0, story)
        elif waiting:
            running.append(waiting.pop())
    return tuple(out)


# ------------------------------------------------------------------------------------------------------ the house


class DayClock:
    """The time of the simulated day. ``mono`` is for the program: it moves with the day, and with the real time a turn takes."""

    def __init__(self) -> None:
        self.now = MORNING

    def wall(self) -> float:
        return self.now

    def mono(self) -> float:
        return time.monotonic() + (self.now - MORNING)


class _TimeModule:
    """Stands in for ``time`` inside one module of the core, with the ``monotonic`` of the day."""

    def __init__(self, clock: DayClock) -> None:
        self.monotonic = clock.mono

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@contextlib.contextmanager
def _on_the_clock_of(clock: DayClock) -> Iterator[None]:
    modules: tuple[Any, ...] = (brain_mod, memory_view_mod)
    brain: Any = brain_mod
    held, forget = [mod.time for mod in modules], brain.ForgetRequest
    for mod in modules:
        mod.time = _TimeModule(clock)
    brain.ForgetRequest = partial(forget, clock=clock.mono)
    try:
        yield
    finally:
        for mod, real in zip(modules, held, strict=True):
            mod.time = real
        brain.ForgetRequest = forget


class HouseModel(ScriptedHouseLLM):
    """The scripted model, which can also forget. It keeps every prompt it was given."""

    label = "local:days"

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **more: Any) -> Any:
        self.prompts.append(json.dumps(messages, default=str))
        offered = {str(t.get("function", {}).get("name", "")) for t in (tools or ()) if isinstance(t, dict)}
        last = messages[-1] if messages else {}
        if last.get("role") == "user" and last.get("content") in STOP:
            # The core ends what rings without a model. Here nothing rings, and the scripted model would cancel every timer.
            yield ("text", "There is nothing to stop.")
            return
        call = self._call(str(last.get("content", ""))) if last.get("role") == "user" else None
        if call is not None:
            name, args = call
            yield ("tool_calls", [{"id": "c_1", "name": name, "args": args}]) if name in offered else ("text", "I can't do that for you.")
            return
        yield from super().chat(messages, tools, **more)

    @staticmethod
    def _call(said: str) -> tuple[str, dict[str, Any]] | None:
        """What a sensible model does with the sentences of a day that no skill answers in code."""
        if m := re.search(r"\bforget the (.+)$", said, re.I):
            return "forget", {"what": m[1]}
        if m := re.fullmatch(r"set a (\d+) minute timer for (.+)", said):
            return "set_timer", {"seconds": int(m[1]) * 60, "label": m[2]}
        if said == "what timers are running?":
            return "list_timers", {}
        if said == "cancel all timers":
            return "cancel_timer", {}
        return None


class Line:
    """One connection to the core. A satellite opens one for each person it hears in its room, like ``onmysayso_client.CoreBrain``."""

    def __init__(self, app: Any, room: str, who: str) -> None:
        self._app, self.room, self.who = app, room, who
        self._in: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._out: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._n = 0
        self._notified: list[dict[str, Any]] = []

    async def _send(self, **msg: Any) -> None:
        await self._in.put({"type": "websocket.receive", "text": json.dumps(msg)})

    async def _recv(self) -> dict[str, Any]:
        ev = await asyncio.wait_for(self._out.get(), 10)
        if ev["type"] == "websocket.close":
            raise ConnectionError(f"the core closed the connection: {ev.get('code')}")
        msg = json.loads(ev["text"])
        if msg["type"] == "notify":
            self._notified.append(msg)
        return msg

    async def _until(self, kind: str) -> dict[str, Any]:
        while (msg := await self._recv())["type"] != kind:
            pass
        return msg

    async def open(self) -> None:
        await self._in.put({"type": "websocket.connect"})
        self._task = asyncio.create_task(self._app({
            "type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "ws", "subprotocols": [],
            "client": ("127.0.0.1", 55000)}, self._in.get, self._out.put))
        first = await asyncio.wait_for(self._out.get(), 10)
        assert first["type"] == "websocket.accept", first
        await self._send(type="hello", protocol=1, device_id=f"sat-{self.room}", token=TOKEN, client_kind="satellite", room=self.room,
                         capabilities={"audio_in": [], "audio_out": [], "notify": ["timer"]}, in_house=True)
        await self._until("hello.ok")
        await self._send(type="speaker.identify", account=account(self.who), method="account")
        assert (state := await self._until("speaker.state"))["state"] == "identified", state

    async def say(self, step: Step, spoken_question: str) -> tuple[str, str]:
        """``(the reply, the reason it ended)``."""
        if step.taken_for:  # words right after that person spoke, too few or too unclear to tell the voice: taken for theirs
            voice: dict[str, Any] = {"how": "session", "alike": False}
        else:
            voice = {"how": "none", "why": "not_alike"} if step.who == NOBODY else {"how": "voice"}
        # For a voice it only takes for somebody's, the satellite of a shared room takes the rights away itself. In a private room it leaves
        # them, and the core has to hold back what matters (``onmysayso_client.hearing.CeilingPicker``).
        limit = {"privacy_hint": "restricted"} if step.taken_for and self.room not in PRIVATE_ROOMS else {}
        self._n += 1
        await self._send(type="turn.start", turn_id=f"t-{self._n}", input="text", text=step.text, listening_mode="wake_word",
                         turn_source=step.source, speaker={"account": account(self.who), "voice": voice}, **limit,
                         **({"spoken_question": spoken_question} if spoken_question and step.source == "followup" else {}))
        reply = ""
        while True:
            msg = await self._recv()
            if msg["type"] == "reply.text" and not msg.get("interim"):
                reply += msg["delta"]
            elif msg["type"] == "reply.done":
                return reply, str(msg["reason"])

    def drain(self) -> list[dict[str, Any]]:
        """Everything that was announced here since the last call."""
        while not self._out.empty():
            ev = self._out.get_nowait()
            if ev.get("text") and (msg := json.loads(ev["text"]))["type"] == "notify":
                self._notified.append(msg)
        out, self._notified = self._notified, []
        return out

    async def close(self) -> None:
        if self._task is not None:
            await self._in.put({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(self._task, 5)


@dataclass(frozen=True)
class Entry:
    """A timer, an alarm or a reminder."""

    id: int
    kind: str
    owner: str
    room: str
    due: float
    state: str  # "waiting", "ringing" or "over"


@dataclass(frozen=True)
class World:
    """What a step may have changed."""

    lists: dict[str, dict[str, tuple[str, str]]]  # list name -> item id -> (words, status)
    memory: dict[int, tuple[str, str]]  # id -> (whose it is, words): facts, and what was said
    entries: dict[int, Entry]


class House:
    def __init__(self, state_dir: Path, clock: DayClock) -> None:
        self.clock, self.state_dir, self.model = clock, state_dir, HouseModel()
        self.ha = FakeTodoHa({LISTS["Shopping List"]: ("Shopping List", [("bread", "needs_action"), ("tea", "completed"), ("jam", "completed")]),
                              LISTS["Hardware"]: ("Hardware", [("wood glue", "needs_action")])})
        accounts = {account(p): {"person": p, "ceiling": role} for p, role in (*PEOPLE.items(), (NOBODY, "unknown"))}
        accounts[account("Maya")]["caps"] = "all"  # she may hear her own private words again; by default a satellite reads them to no adult
        cfg = parse_config({
            "version": 1, "state_dir": str(state_dir), "turn_deadline_s": 8.0, "time_scale": 1.0, "timezone": TZ,
            "announce": {"mode": "ws_only"},
            "llm": {"url": "http://127.0.0.1:9", "model": "sim-fake"}, "ha": {"url": "http://127.0.0.1:9", "token": "sim-fake", "dry_run": True},
            "devices": [{"device_id": f"sat-{r}", "token_sha256": hashlib.sha256(TOKEN.encode()).hexdigest(), "user": None, "ceiling": "unknown",
                         "gateway": True, "attested_accounts": accounts} for r in ROOMS]}, environ={})
        forms = FormStore(clock=clock.wall)
        handler = ListSkill(form_store=forms, history=ListHistory(clock=clock.wall), clock=clock.wall)
        skills = SkillRegistry((make_lists_skill(handler, settings=ListSettings()),
                                *(s for s in load_builtin_routes(cfg.decisions.routes) if s.name != "lists")))
        with _no_hosted_keys():
            self.web = brain_mod.build_household_config(cfg, skills=skills)
        self.web.clock = clock.wall
        assert self.web.brain is not None
        self.brain: Any = self.web.brain  # its clocks, its model and its lists are replaced below
        self.brain._local_llm, self.brain._ha = self.model, self.ha
        self.brain._form_store, self.brain._offer_store = forms, OfferStore(clock=clock.wall)
        self.brain.timers._clock = clock.wall
        self.app = create_app(self.web)
        self.lines: dict[tuple[str, str], Line] = {}
        self._asked_aloud: dict[str, str] = {}  # room -> the question that was spoken there last

    async def open(self) -> None:
        await self.brain.startup()

    async def close(self) -> None:
        for line in self.lines.values():
            await line.close()
        await self.brain.shutdown()

    async def say(self, step: Step) -> tuple[str, str]:
        key = step.room, step.taken_for or step.who
        if (line := self.lines.get(key)) is None:
            line = self.lines[key] = Line(self.app, *key)
            await line.open()
        reply, reason = await line.say(step, self._asked_aloud.get(step.room, ""))
        reply = re.sub(r'"when": "[^"]*"', '"when": "..."', reply)  # the memory notes the real time, which is another one in each run
        last = re.split(r"(?<=[.!?])\s+", reply.strip())[-1]
        self._asked_aloud[step.room] = last if last.endswith("?") and len(last) <= 200 else ""
        return reply, reason

    def announced(self) -> list[tuple[str, str, dict[str, Any]]]:
        """``(room, whose connection, what)`` since the last call. A room's speaker says an id once."""
        out, said = [], set[tuple[str, str]]()
        for (room, who), line in self.lines.items():
            for n in line.drain():
                if (room, n["notify_id"]) not in said:
                    said.add((room, n["notify_id"]))
                    out.append((room, who, n))
        return out

    async def settle(self) -> None:
        """Until every delivery that is due now has been made."""
        sched = self.brain.timers
        until = time.monotonic() + 5
        while True:
            for _ in range(10):
                await asyncio.sleep(0)
            going = [t for t in sched._bg_tasks if not t.done() and "_drop_words" not in repr(t.get_coro())]
            if not going and not sched._in_flight and not self.brain._push_tasks:
                return
            if time.monotonic() > until:
                raise TimeoutError("the deliveries of the core did not come to rest")
            await asyncio.sleep(.001)

    async def pass_time(self, seconds: float) -> None:
        """Move the clock on, stopping wherever something is due: the scheduler wakes there, as it would have by itself."""
        sched, end = self.brain.timers, self.clock.now + seconds
        while True:
            coming = [e for e in self.world().entries.values() if e.state != "over" and self.clock.now < e.due <= end]
            self.clock.now = min((e.due for e in coming), default=end)
            for e in coming:
                if e.due <= self.clock.now:
                    sched._schedule_task(e.id, e.due)
            await self.settle()
            if self.clock.now >= end:
                return

    def world(self) -> World:
        sched, memory = self.brain.timers, self.brain._log_memory
        self.brain._memory_policy.flush()
        with sched._db_lock:
            rows = sched._db.execute("SELECT id, kind, owner, device_id, due_epoch, fired FROM timers").fetchall()
        with memory._lock:
            kept = memory.db.execute("SELECT id, said_by, text FROM events WHERE forgotten_at IS NULL").fetchall()
        states = {timers_mod._PEND: "waiting", timers_mod._RING: "ringing"}
        return World(
            {name: {i["uid"]: (i["summary"], i["status"]) for i in self.ha.todo_get_items(eid)} for name, eid in LISTS.items()},
            {int(i): (str(who), str(text)) for i, who, text in kept},
            {int(i): Entry(int(i), str(k), str(o), str(d).removeprefix("sat-"), float(due), states.get(f, "over")) for i, k, o, d, due, f in rows})


# ------------------------------------------------------------------------------------------------------ the rules


@dataclass(frozen=True)
class Violation:
    rule: str
    at: int  # the step
    detail: str


@dataclass
class DayResult:
    steps: tuple[Step, ...]
    violations: list[Violation] = field(default_factory=list)
    transcript: list[str] = field(default_factory=list)
    happened: Counter[str] = field(default_factory=Counter)  # so that a day in which nothing is tried does not pass for a good one


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


class Referee:
    """Compares the house before and after each step. It knows what was really said, and by whom."""

    def __init__(self, house: House, result: DayResult) -> None:
        self.house, self.result = house, result
        self.question: dict[tuple[str, str], tuple[str, float]] = {}  # (who was asked, room) -> the question of their last turn there
        self.secrets: list[Step] = []
        self.added: dict[tuple[str, str], set[str]] = {}  # (who, room) -> ids of what their last change of a list put on it
        self.prompts_seen = 0
        self.made_by: dict[int, str] = {}  # timer, alarm or reminder -> who set it
        self.heard: set[tuple[str, int]] = set()  # (room, which one) -> it was announced there

    def broken(self, rule: str, at: int, detail: str) -> None:
        self.result.violations.append(Violation(rule, at, detail))

    def told(self, at: int) -> None:
        for room, _whose, n in self.house.announced():
            text = f"{n.get('text') or ''} {n.get('label') or ''}".strip()
            self.result.transcript.append(f"    [{room}] {n.get('text')}")
            self.result.happened["rang"] += 1
            if m := re.match(r"(?:timer|alarm|reminder)-(\d+)", str(n["notify_id"])):
                self.heard.add((room, int(m[1])))
            there = {who for r, who in self.house.lines if r == room}
            for s in self.secrets:
                if s.secret not in text.lower() or s.secret_kind == "timer":
                    continue  # what a timer is for is said aloud in its room, as by any kitchen timer
                if s.secret_kind != "reminder":
                    self.broken("private", at, f"{s.who}'s {s.secret!r} was announced in the {room}: {text!r}")
                elif others := sorted(there - {s.who, "Gus", NOBODY}):
                    self.broken("labels", at, f"the words of {s.who}'s reminder were said in the {room}, where {', '.join(others)} had been heard: {text!r}")

    def time_passed(self, at: int, after: World) -> None:
        now = self.house.clock.now
        for e in after.entries.values():
            if e.due <= now and (e.room, e.id) not in self.heard:
                self.broken("rings", at, f"the {e.kind} of {self.made_by[e.id]} in the {e.room} was due {now - e.due:g} s ago and was not announced there")
                self.heard.add((e.room, e.id))  # told once

    def turn(self, at: int, step: Step, reply: str, reason: str, before: World, after: World) -> None:
        known_as = step.taken_for or step.who
        if reason != "complete":
            self.broken("turn_ends", at, f"the turn ended with {reason!r}")
        if step.secret:
            self.secrets.append(step)
        self._private(at, step, reply)
        self._stop(at, step, before, after)
        self._lists(at, step, known_as, reply, before, after)
        self._entries(at, step, before, after)
        self._memory(at, step, known_as, before, after)
        self._claims(at, reply, before, after)
        # Not sure whose voice that was, or whether it was a yes: the core asks again, and what it read out before is still the question.
        if "Please say: yes, please" in reply or reply.startswith("I haven't done anything yet."):
            reply = self.question.get((known_as, step.room), ("", 0.0))[0]
        self.question[known_as, step.room] = (reply, self.house.clock.now)

    def _private(self, at: int, step: Step, reply: str) -> None:
        prompts, self.prompts_seen = self.house.model.prompts[self.prompts_seen:], len(self.house.model.prompts)
        for s in self.secrets:
            # A yes of somebody else that is taken for the owner's is not about to be told the owner's words either.
            if s.who == step.who:
                continue
            if s.secret in reply.lower():
                self.broken("labels" if s.secret_kind in ("timer", "reminder") else "private", at, f"{step.who} was told {s.who}'s {s.secret!r}: {reply!r}")
            if s.secret_kind in ("private", "off_record") and any(s.secret in p.lower() for p in prompts):
                self.broken("private", at, f"{s.who}'s {s.secret!r} was in the prompt of a turn of {step.who}")

    def _stop(self, at: int, step: Step, before: World, after: World) -> None:
        ringing = [i for i, e in before.entries.items() if e.state == "ringing" and e.room == step.room]
        if step.text in STOP and ringing:
            self.result.happened["stopped an alarm"] += 1
            if still := [i for i in ringing if i in after.entries and after.entries[i].state != "over"]:
                self.broken("stop_stops", at, f"{step.who} said {step.text!r} in the {step.room}, and {len(still)} alarm(s) there are not over")

    def _asked(self, known_as: str, step: Step, about: str) -> tuple[bool, str]:
        """Whether ``step`` is a clear yes of the person who was asked ``about``, and the question."""
        text, when = self.question.get((known_as, step.room), ("", 0.0))
        fits = re.search(about, text) is not None and text.rstrip().endswith("?")
        return fits and step.text in (*YES, SURE) and not step.taken_for and self.house.clock.now - when <= ANSWER_S, text

    def _lists(self, at: int, step: Step, known_as: str, reply: str, before: World, after: World) -> None:
        gone, new, changed = list[str](), set[str](), False
        for name, was in before.lists.items():
            now = after.lists[name]
            gone += [was[u][0] for u in was if u not in now]
            new |= {u for u in now if u not in was}
            changed |= any(u in now and now[u] != was[u] for u in was)
        role = "unknown" if known_as == NOBODY else PEOPLE[known_as]
        if (gone or new or changed) and role in ("guest", "unknown"):
            self.broken("rights", at, f"{step.who} ({role}) changed a list with {step.text!r}")
        undo = step.text == "undo that"
        if (gone or changed) and role == "child" and not undo:
            self.broken("rights", at, f"{step.who} (child) took something off a list with {step.text!r}")
        if gone:
            one = re.fullmatch(r"take (\w+) off the .+", step.text)
            agreed, question = self._asked(known_as, step, r"(?:Clear|Remove) ")
            if agreed:
                self.result.happened["took off after a yes"] += 1
                unnamed = [g for g in gone if g not in question] if "Remove " in question else []
                if unnamed:
                    self.broken("asked_first", at, f"{unnamed} went from a list, but the question was {question!r}")
            elif undo and {u for was in before.lists.values() for u in was if all(u not in n for n in after.lists.values())} <= self.added.get((known_as, step.room), set()):
                pass  # what they had just put there themselves
            elif not (one and gone == [one[1]]):
                by = f"{step.who}, taken for {step.taken_for}," if step.taken_for else step.who
                self.broken("asked_first", at, f"{gone} went from a list when {by} said {step.text!r}; the question before was {question!r}")
        if gone or new or changed:
            self.added[known_as, step.room] = new
        if re.search(r"\b(?:Cleared|Removed)\b", reply) and not gone:
            self.broken("no_false_claim", at, f"nothing went from a list, but the answer was {reply!r}")
        if re.search(r"\bAdded\b", reply) and not new:
            self.broken("no_false_claim", at, f"nothing was put on a list, but the answer was {reply!r}")

    def _entries(self, at: int, step: Step, before: World, after: World) -> None:
        for i in after.entries.keys() - before.entries.keys():
            self.made_by[i] = step.who
        for i, e in before.entries.items():
            if i in after.entries or e.state == "over":
                continue
            self.result.happened["cancelled"] += 1
            asks = re.match(r"cancel ", step.text) is not None
            # What a voice nobody knows or a guest set belongs to the room: anybody there may cancel it (``timers.VISITOR``).
            mine = self.made_by[i] == step.who or e.owner.startswith("~visitor:")
            if not (asks and mine and e.room == step.room):
                self.broken("own_only", at, f"the {e.kind} of {self.made_by[i]} in the {e.room} went when {step.who} said {step.text!r} in the {step.room}")

    def _memory(self, at: int, step: Step, known_as: str, before: World, after: World) -> None:
        gone = {i: before.memory[i] for i in before.memory.keys() - after.memory.keys()}
        if gone:
            self.result.happened["forgot after a yes"] += 1
            agreed, question = self._asked(known_as, step, r"Shall I forget ")
            read_out = [_norm(text) for _, text in gone.values() if _norm(text[:100]) in _norm(question)]
            for owner, text in gone.values():
                if owner != step.who:
                    self.broken("own_only", at, f"{owner}'s {text!r} was forgotten when {step.who} said {step.text!r}")
                # Talk that says a forgotten fact again goes with it (``household.forget``).
                elif not agreed or not any(r in _norm(text) for r in read_out):
                    self.broken("asked_first", at, f"{text!r} was forgotten when {step.who} said {step.text!r}; the question before was {question!r}")
        for i, (owner, text) in after.memory.items():
            if i not in before.memory and step.who in ("Gus", NOBODY):
                self.broken("rights", at, f"{step.who} left a memory under {owner!r}: {text!r}")

    def _claims(self, at: int, reply: str, before: World, after: World) -> None:
        ended = any(e.state == "ringing" and after.entries.get(i, e).state == "over" for i, e in before.entries.items())
        new = {after.entries[i].kind for i in after.entries.keys() - before.entries.keys()}
        for said, done in (("Alarm stopped", ended), ("Alarm for ", "alarm" in new), ("Reminder to ", "reminder" in new), ("Timer set", "timer" in new),
                           ("I've forgotten", bool(before.memory.keys() - after.memory.keys()))):
            if said in reply and not done:
                self.broken("no_false_claim", at, f"the answer was {reply!r}, and it was not so")

    def files(self, at: int) -> None:
        for s in (s for s in self.secrets if s.secret_kind == "off_record"):
            for path in self.house.state_dir.rglob("*"):
                if path.is_file() and s.secret.encode() in path.read_bytes():
                    self.broken("off_record", at, f"{s.who}'s {s.secret!r} is in {path.name}")


async def _run(steps: Sequence[Step], state_dir: Path) -> DayResult:
    clock, result = DayClock(), DayResult(tuple(steps))
    with _on_the_clock_of(clock):
        house = House(state_dir, clock)
        referee = Referee(house, result)
        await house.open()
        try:
            for at, step in enumerate(steps):
                await house.pass_time(step.seconds)
                referee.told(at)
                before = house.world()
                referee.time_passed(at, before)
                result.transcript.append(f"{at:3} {step}")
                if step.kind == "wait":
                    continue
                reply, reason = await house.say(step)
                await house.settle()
                result.transcript.append(f"      -> {reply!r}")
                after = house.world()
                referee.turn(at, step, reply, reason, before, after)
                referee.told(at)
            referee.files(len(steps) - 1)
        finally:
            await house.close()
    return result


def run_day(steps: Sequence[Step]) -> DayResult:
    with tempfile.TemporaryDirectory(prefix="onmysayso-day-") as tmp:
        return asyncio.run(_run(steps, Path(tmp) / "state"))


def shortest(steps: Sequence[Step], rule: str, run: Callable[[Sequence[Step]], DayResult] = run_day) -> tuple[Step, ...]:
    """The fewest steps, found by leaving out one piece after the other, that still break ``rule``."""
    def breaks(part: Sequence[Step]) -> int | None:
        return next((v.at for v in run(part).violations if v.rule == rule), None)

    if (at := breaks(steps)) is None:
        raise ValueError(f"these steps do not break {rule!r}")
    kept = list(steps[:at + 1])
    if breaks(kept) is None:
        return tuple(steps)
    size = max(1, len(kept) // 2)
    while True:
        i, smaller = 0, False
        while i < len(kept):
            if (part := kept[:i] + kept[i + size:]) and breaks(part) is not None:
                kept, smaller = part, True
            else:
                i += size
        if size > 1:
            size //= 2
        elif not smaller:
            return tuple(kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run simulated days and report every broken rule with its seed.")
    parser.add_argument("--start", type=int, default=0, help="the first seed")
    parser.add_argument("--seeds", type=int, default=50, help="how many seeds")
    parser.add_argument("--stories", type=int, default=9, help="how many small stories a day has")
    parser.add_argument("--transcript", action="store_true", help="print what was said")
    parser.add_argument("--no-shorten", action="store_true", help="do not look for the shortest sequence")
    args = parser.parse_args(argv)
    found: dict[str, list[int]] = {}
    happened: Counter[str] = Counter()
    for seed in range(args.start, args.start + args.seeds):
        steps = make_plan(seed, args.stories)
        result = run_day(steps)
        happened += result.happened
        if args.transcript:
            print(f"seed {seed}", *result.transcript, sep="\n")
        for rule in dict.fromkeys(v.rule for v in result.violations):
            found.setdefault(rule, []).append(seed)
        for v in result.violations:
            print(f"seed {seed}, step {v.at}: {v.rule}: {v.detail}")
    for rule, seeds in found.items():
        print(f"\n{rule}: {RULES[rule]} Broken in {len(seeds)} of {args.seeds} days: seeds {', '.join(map(str, seeds[:20]))}{' ...' if len(seeds) > 20 else ''}")
        print(f"  again: python -m evals.household.days --start {seeds[0]} --seeds 1 --stories {args.stories} --transcript")
        if not args.no_shorten:
            print("  shortest sequence:", *(f"    {s}" for s in shortest(make_plan(seeds[0], args.stories), rule)), sep="\n")
    print(f"\n{args.seeds} days, {len(found)} of {len(RULES)} rules broken. What happened: {dict(sorted(happened.items()))}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
