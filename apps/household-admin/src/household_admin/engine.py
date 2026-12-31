"""The one place where an operation is carried out, whoever asks for it and by whatever road.

Rights, checking of the input, asking first, writing, the history and hiding of secrets all happen in ``Engine.call``. A route and
an MCP tool only carry a name, an input and a caller to it, and carry its answer back.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from household_admin.files import HIDDEN, FileError, clean
from household_admin.registry import Kind, Operation, Registry, Right
from household_admin.shapes import problems
from household_admin.store import Preview, Refused, Workspace

if TYPE_CHECKING:
    from household_admin.auth import Auth
    from household_admin.live import Live
    from household_admin.pairing import Pairings

CONFIRM_WITHIN_S = 300
MOST_WAITING = 50  # questions of one caller: a new one takes the place of their oldest, and never of somebody else's


@dataclass(frozen=True)
class Caller:
    """Who asks. ``owner``: signed in with the password, on the page. Everybody else has what their token was given."""

    id: str
    name: str
    owner: bool = False
    words: bool = False  # may read what people said
    groups: frozenset[str] = frozenset()  # may change things in these groups
    anybody: bool = False  # nobody is signed in

    def may(self, op: Operation) -> bool:
        if op.right is Right.CODE:
            return True
        if self.anybody:
            return False
        if self.owner:
            return True
        match op.right:
            case Right.READ:
                return True
            case Right.WORDS:
                return self.words
            case Right.CHANGE:
                return op.group in self.groups
            case _:
                return False


ANYBODY = Caller("anybody", "a new device", anybody=True)


@dataclass
class Context:
    """What an operation may use."""

    ws: Workspace
    live: Live
    auth: Auth
    pairings: Pairings
    registry: Registry
    caller: Caller
    clock: Callable[[], float]
    page_address: str = ""  # where the page is reached
    core_url: str = ""  # where a satellite reaches the core
    forget: Callable[[str], None] = lambda _id: None  # drops the open questions of an access that ended


@dataclass(frozen=True)
class Answer:
    """``done``: ``result`` is what the operation gives. ``ask``: nothing was done, and ``question`` says what would be."""

    status: str
    result: Any = None
    question: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, **({"question": self.question} if self.question is not None else {"result": self.result})}


@dataclass
class _Waiting:
    caller: str
    operation: str
    digest: str
    until: float


@dataclass
class Engine:
    ws: Workspace
    live: Live
    auth: Auth
    pairings: Pairings
    registry: Registry
    clock: Callable[[], float] = time.time
    page_address: str = "http://127.0.0.1:8790"
    core_url: str = "ws://127.0.0.1:8765/ws"
    _waiting: dict[str, _Waiting] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def call(self, name: str, args: Mapping[str, Any], caller: Caller, *, confirm: str = "", look: bool = False) -> Answer:
        """Carry out one operation. ``look``: only say what it would do. ``confirm``: the number of the question that is answered yes."""
        op = self.registry.get(name)
        if op is None:
            raise Refused(f"There is no operation {name[:80]!r}.", code="not_found", status=404)
        if not caller.may(op):
            raise Refused("Sign in first." if caller.anybody else f"This access may not do that ({op.name}).",
                          code="sign_in" if caller.anybody else "not_allowed", status=401 if caller.anybody else 403,
                          hint="" if caller.anybody else op.page_only or "The owner decides on the page, under Settings, what an app may do.")
        given = dict(args)
        if wrong := problems(op.takes, given):
            raise Refused("; ".join(wrong[:5]).capitalize() + ".", code="bad_input", status=400)
        if not op.exact and HIDDEN in json.dumps(given, ensure_ascii=False):
            raise Refused("A hidden value stands in this. Write it out in full, or leave that part as it was.", code="bad_input", status=400)
        ctx = Context(self.ws, self.live, self.auth, self.pairings, self.registry, caller, self.clock, self.page_address, self.core_url, self.forget)
        try:
            answer = self._edit(op, ctx, given, confirm, look) if op.kind is Kind.EDIT else self._run(op, ctx, given, confirm, look)
        except FileError as exc:
            raise Refused(str(exc)) from None
        except Refused as exc:
            secrets_now = self.ws.secrets()
            raise Refused(clean(str(exc), secrets_now), code=exc.code, hint=clean(exc.hint, secrets_now), status=exc.status) from None
        if op.exact and op.kind is Kind.READ:  # a text that comes back to be saved: its secrets are hidden by place, and anything more would damage it
            return answer
        secrets_now = self.ws.secrets()
        return Answer(answer.status, clean(answer.result, secrets_now), clean(answer.question, secrets_now))

    def _run(self, op: Operation, ctx: Context, args: dict[str, Any], confirm: str, look: bool) -> Answer:
        if op.confirm and op.changes and (look or op.asks_if is None or op.asks_if(args)):
            told = op.tells(ctx, args) if op.tells else []
            preview = Preview(_digest(op.name, {"args": args, "told": told}), op.name, op.asks, [], told, {"core": False, "satellites": []}, [])
            if look or not confirm:
                return self._ask(op, ctx.caller, preview, args)
            self._answered(confirm, op, ctx.caller, preview, args)
        elif look and op.changes:
            raise Refused("There is nothing to look at first: this does one small thing.", code="bad_input", status=400)
        return Answer("done", op.run(ctx, args))

    def _edit(self, op: Operation, ctx: Context, args: dict[str, Any], confirm: str, look: bool) -> Answer:
        with self.ws.exclusive():
            if op.name == "history.undo":
                self._may_undo(ctx.caller, args["id"])
            preview, draft, now = self.ws.preview(op.name, args, lambda d: op.run(ctx, d, args))
            if not preview.changes:
                raise Refused("That is how it is already.", code="nothing")
            if preview.owner and not ctx.caller.owner:
                raise Refused(f"Only the owner changes this, on the page: {', '.join(preview.owner[:3])}{' and more' if len(preview.owner) > 3 else ''}.", code="not_allowed", status=403,
                              hint="It decides where words, sound or keys go, who gets in, or what the rules are.")
            if look or ((preview.widens or op.confirm) and not confirm):
                return self._ask(op, ctx.caller, preview, args)
            if confirm:
                self._answered(confirm, op, ctx.caller, preview, args)
            undoes = args["id"] if op.name == "history.undo" else ""
            return Answer("done", self.ws.apply(preview, draft, now, by=ctx.caller.name, undoes=undoes))

    def _may_undo(self, caller: Caller, change_id: str) -> None:
        """Undoing does something as well: it needs the right to do what is undone."""
        for name in self.ws.action_of(change_id):
            done = self.registry.get(name)
            if name != "history.undo" and not caller.owner and (done is None or not caller.may(done)):
                raise Refused(f"This access may not do that ({name}), so it may not undo it either.", code="not_allowed", status=403, hint="The owner decides on the page, under Settings, what an app may do.")

    def forget(self, caller_id: str) -> None:
        """Every question that waits for a yes of somebody whose access ended."""
        with self._lock:
            self._waiting = {n: w for n, w in self._waiting.items() if w.caller != caller_id}

    def _ask(self, op: Operation, caller: Caller, preview: Preview, args: dict[str, Any]) -> Answer:
        number = secrets.token_urlsafe(12)
        with self._lock:
            now = self.clock()
            self._waiting = {n: w for n, w in self._waiting.items() if w.until > now}
            digest = preview.id + _digest(op.name, args)  # asked once more, for more time: the new number takes the place of the old one
            self._waiting = {n: w for n, w in self._waiting.items() if (w.caller, w.operation, w.digest) != (caller.id, op.name, digest)}
            for old in [n for n, w in self._waiting.items() if w.caller == caller.id][:1 - MOST_WAITING]:
                del self._waiting[old]
            self._waiting[number] = _Waiting(caller.id, op.name, digest, now + CONFIRM_WITHIN_S)
        return Answer("ask", question={
            "number": number, "expires_in_s": CONFIRM_WITHIN_S, "title": preview.title, "says": op.confirm, "changes": preview.changes,
            "widens": preview.widens, "restart": preview.restart, "warnings": preview.warnings, "can_undo": op.undo})

    def _answered(self, number: str, op: Operation, caller: Caller, preview: Preview, args: dict[str, Any]) -> None:
        """The number is used up, whatever comes of it. It stands for one caller, one input and one state of the settings."""
        with self._lock:
            waiting = self._waiting.pop(number, None)
        if waiting is None or waiting.until <= self.clock() or waiting.caller != caller.id or waiting.operation != op.name:
            raise Refused("That question is over. Ask again to see what would change.", code="confirm_expired", status=409)
        if waiting.digest != preview.id + _digest(op.name, args):
            raise Refused("Something changed since you were asked. Look at it again.", code="changed_meanwhile", status=409)


def _digest(name: str, args: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps([name, args], sort_keys=True, default=str).encode()).hexdigest()[:24]
