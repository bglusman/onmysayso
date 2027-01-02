"""Sandboxed Lua program host adapter and per-turn runner for ``core-py/household``.

Every nested tool call from a Lua program flows through ``dispatch_tool`` with the turn's own ``ToolContext``,
``TurnDecision``, and ``still_valid`` predicate, so caps, ``Cap.LOCKS`` gating of ``home_assistant``, mid-turn
demotion withdrawal, timer owner/quiet rules, and private refusals apply identically to nested calls.

Cancellation is scoped per connection session and turn id (``f"{conn_session}:{turn_id}"``), never per device.

A program of an identified person goes on after the turn (``GoesOn``, ``BackgroundPrograms``) when it starts a sleep that is too
long to wait for, or is still busy when the turn has to end. It then runs in its own thread, in memory only: it is gone when the core restarts, and it ends when the
connection it was asked on closes. Each later step is decided anew, without the right to locks and covers, and the first step
that fails or is refused ends it. One that only looked something up tells what it printed.
"""

from __future__ import annotations

import importlib
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from onmysayso_programs.registry import ActiveProgramRegistry
from onmysayso_programs.schema import PROGRAM_TOOL
from onmysayso_programs.types import ClockFn, ProgramLimits, ProgramResult, WaitFn
from onmysayso_tools.home import HOME_TOOL, HomeTool
from onmysayso_tools.logic import describe_duration
from onmysayso_tools.outcome import Changed, Failed, Looked, LookupFailed, Malformed, Outcome, Unsure, Untried, went_wrong
from onmysayso_tools.outside import plain
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import Cap

from household.authority import ProgramTerms, cap_for_tool, dispatch_tool, has_forecast, has_home_control, offered_tools
from household.config import DEFAULT_FOREGROUND_S

if TYPE_CHECKING:
    from household.llm import CancelHandle
    from household.policy import TurnDecision


def _always_valid() -> bool:
    return True


def program_key(conn_session: str, turn_id: str) -> str:
    """Cancellation registry key scoped to one connection session and one turn (never device id)."""
    return f"{conn_session}:{turn_id}"


def require_programs_runtime() -> None:
    """Verify ``onmysayso_programs.runner`` and ``lupa`` are importable at startup when ``programs`` is configured."""
    try:
        importlib.import_module("onmysayso_programs.runner")
    except ImportError as exc:
        raise RuntimeError(
            "programs config section requires package 'onmysayso-programs' and 'lupa'"
        ) from exc
    try:
        from onmysayso_lua import load_lupa

        load_lupa()
    except ImportError as exc:
        raise RuntimeError(
            "programs config section requires package 'lupa' (install onmysayso-lua / lupa)"
        ) from exc


REPLY_S = 2.0  # what a program leaves of the turn for the reply
TOLD_MAX_CHARS = 400  # of what a program printed, said without being asked for
STARTED = "Okay, I've started that. Say stop to end it."
STARTED_TOO = "the rest has started, and you can say stop to end it"  # the same beside a failure
_STARTED_RESULT = ("started: the program goes on by itself after this reply. The user has been told that it started and how to stop it. "
                   "It is not finished, so do not say that it is, and do not start it again.")
REFUSED_LATER_LOCKS = Failed("refused: a program may not touch locks or covers after the turn that asked for it",
                             "I only move locks and covers right when you ask, not later")
WITHDRAWN = Failed("refused: speaker identity was withdrawn", "I can't tell any more that it was you who asked")
STEP_FAILED = Failed("error (step_failed): a step had failed, so the program was ended", "that stopped before it was finished")
DISCONNECTED = "we were disconnected"
INTERRUPTED = "the answer in which I started it was interrupted"
MAY_BE_PRIVATE = "I finished what you asked me to look up. It may be private, so ask me again if you want to hear it."

_POLITE = r"(?:(?:hey|ok|okay|say ?so|please|just|now|no|can you|could you|would you|right now|thanks|thank you|for me) )*"
_STOP = re.compile(rf"{_POLITE}(?P<verb>stop|cancel|quit|halt|abort) (?:(?:it|that|this) )?{_POLITE}")  # it names nothing


def _words(text: str) -> set[str]:
    return {w.removesuffix("s") for w in re.findall(r"[a-z0-9]+", text.lower())}


def _texts(code: str) -> list[str]:
    """Every string literal in the source."""
    return [t for pair in re.findall(r'"([^"\n]*)"|\'([^\'\n]*)\'', code) for t in pair if t]


def _read_lua_string(code: str, start: int) -> tuple[str, int]:
    """Read a single- or double-quoted Lua string literal starting at ``start``; return ``(value, next_index)``."""
    quote = code[start]
    i = start + 1
    n = len(code)
    chars: list[str] = []
    while i < n:
        ch = code[i]
        if ch == "\n":
            break
        if ch == "\\" and i + 1 < n:
            chars.append(code[i + 1])
            i += 2
            continue
        if ch == quote:
            return "".join(chars), i + 1
        chars.append(ch)
        i += 1
    return "".join(chars), i


def _plain_calls(code: str) -> bool:
    """Whether every ``call`` in ``code`` is written out: called directly, with the request in place as a literal.

    A request held in a variable or a table, or ``call`` under another name, cannot be read from the source.
    """
    bare = re.sub(r"--[^\n]*", "", re.sub(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', "S", code))
    value = r"(?:S|\d+|true|false)"
    table = rf"\{{\s*(?:\w+\s*=\s*{value}\s*,?\s*)*\}}"
    written_out = rf"\bcall\s*\(\s*S\s*(?:,\s*{table}\s*)?\)"
    return not re.search(r"\bcall\b", re.sub(written_out, "", bare))


def _call_texts(code: str) -> list[str]:
    """String literals inside ``call(...)`` invocations that may target the home tool.

    Skips ``print(...)`` / comment text and calls whose first argument is a static string literal naming
    another tool, while conservatively scanning calls of the home tool and calls
    whose tool name is computed dynamically (concatenation, variable, ``tools()``).
    """
    out: list[str] = []
    i, n = 0, len(code)
    while i < n:
        if code[i:i + 2] == "--":
            nl = code.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if code[i] in ('"', "'"):
            _, i = _read_lua_string(code, i)
            continue
        if (
            code[i:i + 4] == "call"
            and (i == 0 or not (code[i - 1].isalnum() or code[i - 1] == "_"))
        ):
            j = i + 4
            while j < n and code[j] in " \t":
                j += 1
            if j < n and code[j] == "(":
                j += 1
                depth = 1
                literals: list[str] = []
                # Inspect the first argument to see if it is strictly a static non-HOME_TOOL string literal.
                k = j
                while k < n and code[k] in " \t\r\n":
                    k += 1
                static_non_home = False
                if k < n and code[k] in ('"', "'"):
                    first_lit, after_first = _read_lua_string(code, k)
                    m = after_first
                    while m < n and code[m] in " \t\r\n":
                        m += 1
                    if first_lit != HOME_TOOL and m < n and code[m] in (",", ")"):
                        static_non_home = True
                while j < n and depth > 0:
                    if code[j:j + 2] == "--":
                        nl = code.find("\n", j + 2)
                        j = n if nl == -1 else nl + 1
                        continue
                    if code[j] in ('"', "'"):
                        lit, j = _read_lua_string(code, j)
                        if lit:
                            literals.append(lit)
                        continue
                    if code[j] == "(":
                        depth += 1
                    elif code[j] == ")":
                        depth -= 1
                    j += 1
                if not static_non_home:
                    out.extend(literals)
                i = j
                continue
        i += 1
    return out


def why_ended(result: ProgramResult, limits: ProgramLimits) -> str:
    """Why a program did not get to its end, in words that can be said after "because" or a colon; "" when it did or was
    stopped on purpose."""
    if result.ok or result.error_code == "cancelled":
        return ""
    if result.error_code in ("runtime_limit", "sleep_limit"):
        return f"I can only keep something going for {describe_duration(int(limits.max_runtime_s))}"
    if result.error_code == "tool_call_limit":
        return "it took more steps than I may do"
    return "something in it didn't work"


@dataclass(eq=False)
class _Job:
    """One run of a program that may go on after its turn. ``lock`` guards ``result``, ``later``, ``refused``, ``why`` and
    ``quiet``."""

    owner: str  # the person, wherever they are speaking
    session: str  # the connection it was asked on
    device: str
    asked: str  # their words, "" when they may not be repeated
    zone: str | None  # the memory zone they were said in: only a turn of the same one is told them
    cancel: threading.Event = field(default_factory=threading.Event)
    wake: threading.Event = field(default_factory=threading.Event)  # for the turn: it need not wait any more
    lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    result: ProgramResult | None = None
    later: ToolContext | None = None  # set once it has left the turn
    refused: Failed | None = None  # why it could not leave the turn, and so was ended
    started: float = 0.0
    why: str = ""  # why it was ended early
    quiet: bool = False  # ended by the person, by its turn or by the shutdown: there is nothing to tell

    def end(self, why: str = "") -> None:
        """No step begins after this. Without ``why`` nobody is told."""
        with self.lock:
            if why:
                self.why = self.why or why
            else:
                self.quiet = True
        self.cancel.set()


class BackgroundPrograms:
    """The programs that go on after their turn. Thread-safe."""

    def __init__(self, *, limits: ProgramLimits, per_person: int, tell: Callable[..., None],
                 clock: ClockFn = time.monotonic, on_change: Callable[[_Job], None] | None = None) -> None:
        """``tell(device, owner, text)`` brings one sentence to a connection of this person, now or later.
        ``on_change(job)`` runs outside the lock when a job is admitted or dropped."""
        self.limits, self.per_person, self.tell, self.clock = limits, per_person, tell, clock
        self._on_change = on_change
        self._lock = threading.Lock()
        self._jobs: list[_Job] = []

    def admit(self, job: _Job) -> bool:
        with self._lock:
            if sum(j.owner == job.owner and not j.cancel.is_set() for j in self._jobs) >= self.per_person:
                return False
            job.started = self.clock()
            self._jobs.append(job)
        if self._on_change is not None:
            self._on_change(job)
        return True

    def drop(self, job: _Job) -> None:
        with self._lock:
            removed = job in self._jobs
            if removed:
                self._jobs.remove(job)
        if removed and self._on_change is not None:
            self._on_change(job)

    def of(self, owner: str, session: str) -> list[_Job]:
        """This person's, and those asked for on this connection: whoever holds it may stop them, also with fewer rights."""
        with self._lock:
            return [j for j in self._jobs if (j.owner == owner or j.session == session) and not j.cancel.is_set()]

    def end_session(self, session: str) -> None:
        """The connection closed: nobody could stop these or lose the right to them any more."""
        with self._lock:
            jobs = [j for j in self._jobs if j.session == session]
        for job in jobs:
            job.end(DISCONNECTED)

    def shutdown(self, wait_s: float = 2.0) -> None:
        with self._lock:
            jobs = list(self._jobs)
        for job in jobs:
            job.end()
        until = time.monotonic() + wait_s
        for job in jobs:
            if job.thread is not None:
                job.thread.join(max(0.0, until - time.monotonic()))


@dataclass(frozen=True)
class GoesOn:
    """What a program needs to go on after its turn. Built for an identified person on a normal turn only."""

    programs: BackgroundPrograms
    owner: str
    session: str
    device: str
    asked: str
    assistant: Callable[[], Any]  # the tools' surroundings without what belongs to the turn
    decide: Callable[[], TurnDecision | None]  # what the person may do now; None: it is no longer sure who they are
    # Whether what is told of it later stays home, asked then of the tools' surroundings that the program read with.
    stays_home: Callable[[Any], bool] = lambda _assistant: False


def lowered(asked: TurnDecision, now: TurnDecision | None) -> TurnDecision | None:
    """What a later step may do: no more than the turn that asked, no more than now, and never a lock or a cover."""
    if now is None or now.guest or now.private_turn or now.person != asked.person:
        return None
    return replace(asked, access=replace(asked.access, caps=asked.access.caps & now.access.caps & ~Cap.LOCKS))


def _room_refusal(ctx: ToolContext, *, code: str | None = None, args: dict[str, Any] | None = None) -> Failed | None:
    q = getattr(ctx.assistant, "quieter", None)
    return q.script_room(code=code, args=args, room_hint=getattr(ctx.assistant, "room", None),
                         said=str(getattr(ctx.assistant, "said", "") or ""),
                         last_room=getattr(ctx.assistant, "last_speaker_room", None),
                         followup_rooms=getattr(ctx.assistant, "followup_rooms", ())) if q is not None and hasattr(q, "script_room") else None


class CoreHostTools:
    """``HostTools`` implementation delegating every nested call through ``dispatch_tool``."""

    def __init__(
        self,
        ctx: ToolContext,
        *,
        decision: TurnDecision,
        home: HomeTool | None = None,
        still_valid: Callable[[], bool] = _always_valid,
        made: list[tuple[str, dict[str, Any], str]] | None = None,
        job: _Job | None = None,
        decide: Callable[[], TurnDecision | None] = lambda: None,
    ) -> None:
        """``made``: gets every nested call with its result, for judging what the program really changed. ``job``, ``decide``: for a
        program that may go on after the turn, see ``GoesOn``."""
        self._job, self._decide = job, decide
        self.requests: set[str] = set()  # to the home, made already or being made
        self._made = made
        self._ctx = ctx
        self._decision = decision
        self._home = home if home is not None else getattr(ctx.assistant, "home", None)
        self._still_valid = still_valid

    def names(self) -> frozenset[str]:
        """Tool names allowed for this turn (excluding ``run_program``); empty if programs are not permitted."""
        if self._decision.private_turn or not self._decision.allows(cap_for_tool(PROGRAM_TOOL)):
            return frozenset()
        skills = getattr(self._ctx.assistant, "skills", None)
        mcp = getattr(self._ctx.assistant, "mcp", None)
        return frozenset(
            t.name
            for t in offered_tools(decision=self._decision, home=self._home, mcp=mcp, skills=skills,
                                   has_home=has_home_control(self._ctx.assistant), has_open_forecast=has_forecast(self._ctx.assistant))
            if t.name != PROGRAM_TOOL and (mcp is None or mcp.spec(t.name) is None)
        )

    def locks_to_come(self, code: str) -> bool:
        """Whether a request to a lock or a cover is written in a ``call(...)`` in ``code`` that was not made yet."""
        if self._home is None:
            return False
        # Where a call cannot be read, any text in the source may be what it sends.
        texts = _call_texts(code) if _plain_calls(code) else _texts(code)
        return any(self._home.about_locks(t) for t in texts if " " in t.strip() and t not in self.requests)

    def may_tell(self, printed: str) -> str:
        """What may be said, unasked and maybe much later, of what a program printed."""
        now = lowered(self._decision, self._decide())
        if now is None or now.access.caps != self._decision.access.caps & ~Cap.LOCKS:
            return f"I can't tell you what came of something you asked for: {WITHDRAWN.said}."
        if self._decision.holds_private or any(name == "memory_search" for name, _, _ in self._made or ()):
            return MAY_BE_PRIVATE
        text = " ".join(printed.split())
        return text if len(text) <= TOLD_MAX_CHARS else text[:TOLD_MAX_CHARS].rsplit(" ", 1)[0] + " and so on."

    def call(self, name: str, args: dict[str, Any]) -> str:
        """Execute a nested tool call through ``dispatch_tool`` using the turn's own ``ToolContext``."""
        if name == PROGRAM_TOOL:
            return "refused: run_program cannot call itself"
        mcp = getattr(self._ctx.assistant, "mcp", None)
        if mcp is not None and mcp.spec(name) is not None:  # their answers are data that no program may act on
            return Failed("refused: a program cannot use this tool")
        if name == HOME_TOOL:
            self.requests.add(str(args.get("request")))
        later = self._job.later if self._job is not None else None
        q = getattr(self._ctx.assistant, "quieter", None)
        refused = _room_refusal(self._ctx, args=args) if q is not None and name == getattr(q, "tool_name", None) else None
        out = refused if refused is not None else (self._call_later(name, args, later) if later is not None else dispatch_tool(
            name, args, self._ctx, decision=self._decision, still_valid=self._still_valid))
        self._ctx.outside.next_step()  # the script has the result at once, and its next call may hold any of it
        out = plain(out)
        if self._made is not None:
            self._made.append((name, args, out))
        if self._job is not None and self._job.later is not None and went_wrong(out):  # also a call that was running when the turn ended
            said = (
                out.tell(lambda name: _words(name) <= _words(self._job.asked if self._job else ""))
                if isinstance(out, (Failed, LookupFailed))
                else Failed.said
            )
            self._job.end(said.removesuffix(" on this turn"))
        return out

    def _call_later(self, name: str, args: dict[str, Any], ctx: ToolContext) -> str:
        """A step after the turn: who asked and what they may do is looked up again, each time."""
        assert self._job is not None
        if self._job.cancel.is_set():
            return Failed("refused: the program was stopped")
        decision = lowered(self._decision, self._decide())
        if decision is None:
            return WITHDRAWN
        if name == HOME_TOOL and self._home is not None and self._home.about_locks(str(args.get("request"))):
            return REFUSED_LATER_LOCKS
        return dispatch_tool(name, args, ctx, decision=decision, still_valid=lambda: self._decide() is not None)


class TurnPrograms:
    """Per-turn sandboxed Lua program runner attached to ``ctx.assistant.programs``."""

    def __init__(
        self,
        limits: ProgramLimits,
        *,
        registry: ActiveProgramRegistry,
        key: str,
        cancel: CancelHandle | None = None,
        clock: ClockFn | None = None,
        wait_fn: WaitFn | None = None,
        foreground_s: float = DEFAULT_FOREGROUND_S,
        turn_s: float = float("inf"),
    ) -> None:
        """``turn_s``: how long the turn may take from now. ``foreground_s``: a sleep that ends later than this is not waited for
        when the program can go on without the turn; twice this when it has only looked something up so far."""
        self._limits = limits
        self.registry = registry
        self.key = key
        self._cancel = cancel
        self._clock = clock if clock is not None else time.monotonic
        self._wait_fn = wait_fn
        self._foreground_s = foreground_s
        self._turn_ends = self._clock() + turn_s
        self.ran = False  # something was run this turn, whatever came of it
        self.goes_on: GoesOn | None = None  # None: a program ends with its turn
        self.may_stop: Callable[[], list[_Job]] = list  # what runs now that this turn may stop, also when it may start nothing
        self.started: list[_Job] = []  # those of this turn that went on
        self.made: list[tuple[str, dict[str, Any], str]] = []  # the nested calls of this turn's programs, until taken
        self.on_sleep: Callable[[float], None] | None = None  # hears each sleep as it starts

    @property
    def limits(self) -> ProgramLimits:
        """What the model is offered."""
        if self.goes_on is None:
            return self._limits
        bg = self.goes_on.programs.limits
        return ProgramTerms(max_sleep_s=bg.max_sleep_s, max_runtime_s=bg.max_runtime_s, max_tool_calls=bg.max_tool_calls,
                            max_instructions=bg.max_instructions, goes_on=True, running=bool(self.running()))

    def take_made(self) -> list[tuple[str, dict[str, Any], str]]:
        made, self.made = self.made, []
        return made

    def _wait(self, event: threading.Event, seconds: float) -> bool:
        if self.on_sleep is not None and not event.is_set():
            self.on_sleep(seconds)
        return self._sleep(event, seconds)

    def _sleep(self, event: threading.Event, seconds: float) -> bool:
        return event.wait(seconds) if self._wait_fn is None else self._wait_fn(event, seconds)

    def run(
        self,
        code: str,
        *,
        ctx: ToolContext,
        decision: TurnDecision,
        still_valid: Callable[[], bool] = _always_valid,
    ) -> str:
        """Run ``code`` with per-channel/per-turn cancellation; return the tool result string. ``Changed`` with ``STARTED``: it goes on."""
        self.ran = True
        if (refused := _room_refusal(ctx, code=code)) is not None:
            return refused
        if self.goes_on is not None and not decision.guest and not decision.private_turn:
            return self._run_or_go_on(code, self.goes_on, ctx=ctx, decision=decision, still_valid=still_valid)
        from onmysayso_programs.runner import run_program

        made: list[tuple[str, dict[str, Any], str]] = []
        host = CoreHostTools(ctx, decision=decision, still_valid=still_valid, made=made)
        cancel_event = threading.Event()
        if self._cancel is not None:
            self._cancel.add_listener(cancel_event)
        token = self.registry.register(self.key, cancel_event)
        try:
            result = run_program(code, host, self._limits, cancel_event, wait_fn=self._wait, clock=self._clock)
        finally:
            self.registry.unregister(self.key, token)
            if self._cancel is not None:
                self._cancel.remove_listener(cancel_event)
            self.made.extend(made)
        return self._told(result, self._limits, made)

    @staticmethod
    def _told(result: ProgramResult, limits: ProgramLimits, made: list[tuple[str, dict[str, Any], str]]) -> str:
        text = result.to_tool_result()
        if result.ok:
            return Looked(text)  # what it changed is known from its own calls
        tried = any(isinstance(out, Outcome) and not isinstance(out, Untried) for _, _, out in made)
        kind = Failed if tried else Malformed if result.error_code == "syntax_error" else Untried
        limited = result.error_code in ("runtime_limit", "sleep_limit") and limits.max_runtime_s >= 60
        return kind(text, why_ended(result, limits) if limited else "that stopped before it was finished")

    def _run_or_go_on(self, code: str, on: GoesOn, *, ctx: ToolContext, decision: TurnDecision, still_valid: Callable[[], bool]) -> str:
        """The program runs in a thread of its own, and the turn waits for it: until it is done, until it starts a sleep that is too
        long to wait for, or until the turn has to end."""
        from onmysayso_programs.runner import run_program

        now = self._clock()
        left = max(0.0, self._turn_ends - now)
        soon, last = now + min(self._foreground_s, left / 2), now + max(left / 2, left - REPLY_S)
        answer = min(last, now + 2 * self._foreground_s)  # after a look and before any change, the person waits for an answer
        limits = on.programs.limits
        job = _Job(owner=on.owner, session=on.session, device=on.device, asked="" if decision.holds_private else on.asked,
                   zone=decision.memory_zone)
        made: list[tuple[str, dict[str, Any], str]] = []
        host = CoreHostTools(ctx, decision=decision, still_valid=still_valid, made=made, job=job, decide=on.decide)
        if self._cancel is not None:
            self._cancel.add_listener(job.cancel)
        token = self.registry.register(self.key, job.cancel)

        def changed() -> bool:
            return any(isinstance(out, (Changed, Unsure)) for _, _, out in made)

        def leave(*, must: bool) -> None:
            """The program goes on without the turn, or is ended because it may not. Not ``must``: then it stays in the turn."""
            with job.lock:
                if job.result is not None or job.later is not None or job.refused is not None:
                    return
                refused = self._may_go_on(code, job, on, host, made)
                if refused is None:
                    job.later = replace(ctx, assistant=on.assistant())
                    self.registry.unregister(self.key, token)  # from here on ``turn_over`` decides
                    self.started.append(job)
                elif must:
                    job.refused = refused
                    job.cancel.set()
                else:
                    return
            job.wake.set()

        def wait(event: threading.Event, seconds: float) -> bool:
            if job.later is None:
                ends = self._clock() + seconds
                if ends > (answer if made and not changed() else soon):
                    leave(must=ends > last)
            return self._wait(event, seconds) if job.later is None else event.is_set() or self._sleep(event, seconds)

        def tell(text: str) -> None:
            # The turn's surroundings too: a call that was under way when the program went on notes there what it read.
            if any(on.stays_home(c.assistant) for c in (ctx, job.later) if c is not None):
                on.programs.tell(on.device, on.owner, text, stays_home=True)
            else:
                on.programs.tell(on.device, on.owner, text)

        def work() -> None:
            try:
                result = run_program(code, host, limits, job.cancel, wait_fn=wait, clock=self._clock)
            finally:
                self.registry.unregister(self.key, token)
            with job.lock:
                job.result = result
                why = "" if job.later is None or job.quiet else job.why or why_ended(result, limits)
                printed = result.output if job.later is not None and not job.quiet and result.ok and not changed() else ""
            on.programs.drop(job)
            job.wake.set()
            if why:
                tell(f"I stopped something I was doing for you before it was finished: {why}.")
            elif printed.strip():
                tell(host.may_tell(printed))

        job.thread = threading.Thread(target=work, daemon=True, name=f"hh-program-{self.key}")
        job.thread.start()
        if not job.wake.wait(max(0.0, last - self._clock())):
            leave(must=True)
        if job.later is None:
            job.thread.join(1.0)
            if self._cancel is not None:
                self._cancel.remove_listener(job.cancel)
        self.made.extend(made)
        if job.later is not None:
            return Changed(_STARTED_RESULT, STARTED_TOO)
        if job.refused is not None:
            return job.refused
        return self._told(job.result, limits, made) if job.result is not None else STEP_FAILED

    @staticmethod
    def _may_go_on(code: str, job: _Job, on: GoesOn, host: CoreHostTools, made: list[tuple[str, dict[str, Any], str]]) -> Failed | None:
        """None when it may. What is refused later anyway is refused now, while the person is listening."""
        if job.cancel.is_set() or any(went_wrong(out) for _, _, out in made):
            return STEP_FAILED
        if host.locks_to_come(code):
            return REFUSED_LATER_LOCKS
        if not on.programs.admit(job):
            n = on.programs.per_person
            return Failed(f"refused: {n} programs of this person are running already; one has to be stopped first",
                          "I'm already doing as much for you as I can at once, and you can say stop to end it")
        return None

    def turn_over(self, *, reply: str, failed: bool, ended: str = "") -> None:
        """The turn ended, and what it started no longer ends with it. A program that the person was not told of in ``reply`` is
        ended when the turn ``failed``. ``ended``: why the turn was ended on purpose, which ends its programs too."""
        told = any(text.lower() in reply.lower() for text in (STARTED, STARTED_TOO))
        for job in self.started:
            if self._cancel is not None:
                self._cancel.remove_listener(job.cancel)
            if ended or (failed and not told):
                job.end(ended if told else "")

    def running(self) -> list[_Job]:
        return self.may_stop()

    def stop(self, jobs: list[_Job] | None = None) -> str:
        """End ``jobs`` (None: all that this turn may stop). Things stay as the last step left them."""
        jobs = self.running() if jobs is None else jobs
        for job in jobs:
            job.end()
        return Changed("stopped: nothing more of it will be done", "I stopped what was running") if jobs else Untried(
            "nothing is running in the background", "nothing was running")

    def would_stop(self, text: str, *, cautious: bool) -> bool:
        """True when ``stop_asked`` would end a running job for ``text`` (pure check, nothing ended)."""
        m = _STOP.fullmatch(" ".join(re.findall(r"[a-z0-9]+", text.lower())) + " ") if self.running() else None
        return m is not None and not (cautious and m["verb"] == "cancel")

    def stop_asked(self, text: str, *, timers: bool) -> str | None:
        """The reply when ``text`` is a plain "stop" that names nothing and something is running; else None, and nothing was done: what
        "stop the ..." is about is for the model to say. ``timers``: the person has timers, so "cancel" is not clear."""
        if not self.would_stop(text, cautious=timers):
            return None
        self.stop(self.running())
        return "Okay, I stopped that." + (" Your timer is still running." if timers else "")

    def note(self, *, words: bool, zone: str | None) -> str:
        """For the prompt: what is running now. ``words``: this turn, in memory zone ``zone``, may be told what the person said there."""
        if self.goes_on is None:
            return ""
        now = self.goes_on.programs.clock()
        told = [f"one started {describe_duration(max(1, round(now - j.started)))} ago"
                + (f' when the user said "{j.asked[:200]}"' if words and j.asked and j.zone == zone and j.owner == self.goes_on.owner else "") for j in self.running()]
        return "Programs running in the background right now: " + ("; ".join(told) or "none") + "."
