"""The one list of everything that can be read or changed.

An operation is declared once, here with ``read``, ``edit`` or ``act``, and nowhere else. The routes, the OpenAPI file, the tools of
the MCP server and the buttons of the page all come from this list. There is no HTTP and no MCP in this module, and an operation
checks nothing about who calls it: ``engine.Engine`` does that for all of them, in one place.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from household_admin.shapes import Shape, thing

if TYPE_CHECKING:
    from household_admin.engine import Context
    from household_admin.store import Draft

NAME = re.compile(r"[a-z]+\.[a-z]+(_[a-z]+)*")


class Right(enum.Enum):
    """What a caller needs. The owner signed in on the page has all of them."""

    READ = "read"  # settings and state
    WORDS = "words"  # what people said: a right of its own, because whoever reads it may be a model elsewhere
    CHANGE = "change"  # changes in the operation's own group
    OWNER = "owner"  # only the owner, on the page
    CODE = "code"  # nobody is signed in: a one-time code is the right (a new device)


class Kind(enum.Enum):
    READ = "read"
    EDIT = "edit"  # changes settings, through a draft: shown first, checked by the core, written in one step, can be undone
    ACT = "act"  # does something else, once


class Restart(enum.StrEnum):
    NONE = "none"
    CORE = "core"
    SATELLITE = "satellite"
    MAY = "either"


@dataclass(frozen=True)
class Operation:
    name: str
    what: str  # one sentence in plain words
    kind: Kind
    takes: Shape
    gives: Shape
    right: Right
    run: Callable[..., Any]  # READ and ACT: (ctx, args) -> result. EDIT: (ctx, draft, args) -> what was done, in a few words
    restart: Restart = Restart.NONE
    confirm: str = ""  # always ask first, and what to say then. An EDIT also asks whenever it lets more happen
    asks_if: Callable[[dict[str, Any]], bool] | None = None  # with ``confirm``: only this input is asked about
    tells: Callable[[Context, dict[str, Any]], list[str]] | None = None  # with ``confirm``: what this input lets happen, worked out now
    asks: str = ""  # the question in a few words, for an ACT that asks; an EDIT says itself what it did
    page_only: str = ""  # why it is not offered over MCP
    destructive: bool = False  # takes something away that cannot be brought back
    exact: bool = False  # gives or takes a text with hidden values in their places, touched by nothing on the way

    def __post_init__(self) -> None:
        if not NAME.fullmatch(self.name):
            raise ValueError(f"operation {self.name!r} must be called group.verb")
        if not self.what.endswith(".") or "\n" in self.what:
            raise ValueError(f"operation {self.name!r} needs one sentence that says what it does")
        if self.right in (Right.OWNER, Right.CODE) and not self.page_only:
            raise ValueError(f"operation {self.name!r} must say why it is only on the page")
        if {"confirm", "look"} & set(self.takes["properties"]):
            raise ValueError(f"operation {self.name!r}: confirm and look belong to every operation")
        if (self.kind is Kind.ACT and bool(self.confirm)) != bool(self.asks):
            raise ValueError(f"operation {self.name!r}: an act that asks first needs a question, and only that")
        if self.changes and self.right in (Right.READ, Right.WORDS):
            raise ValueError(f"operation {self.name!r} changes something, so reading is not enough")

    @property
    def group(self) -> str:
        return self.name.partition(".")[0]

    @property
    def changes(self) -> bool:
        return self.kind is not Kind.READ

    @property
    def undo(self) -> bool:
        return self.kind is Kind.EDIT

    @property
    def method(self) -> str:
        """Reading is a GET when its input fits in an address."""
        plain = all(p.get("type") in ("string", "number", "integer", "boolean") and p.get("maxLength", 0) <= 200 for p in self.takes["properties"].values())
        return "GET" if self.kind is Kind.READ and plain else "POST"

    @property
    def path(self) -> str:
        return "/api/v1/" + self.name.replace(".", "/")

    @property
    def tool(self) -> str:
        """Its name over MCP, where many clients allow no dot."""
        return self.name.replace(".", "_")


class Registry:
    def __init__(self) -> None:
        self._all: dict[str, Operation] = {}

    def add(self, op: Operation) -> None:
        if op.name in self._all or any(op.tool == other.tool for other in self._all.values()):
            raise ValueError(f"operation {op.name!r} is there already")
        self._all[op.name] = op

    def get(self, name: str) -> Operation | None:
        return self._all.get(name)

    def all(self) -> tuple[Operation, ...]:
        return tuple(self._all.values())

    def groups(self) -> tuple[str, ...]:
        """The groups that a token may be given for changes."""
        return tuple(dict.fromkeys(o.group for o in self._all.values() if o.right is Right.CHANGE and not o.page_only))

    # ---- declaring

    def read(self, name: str, what: str, *, gives: Shape, takes: dict[str, Shape] | None = None, needs: tuple[str, ...] = (),
             right: Right = Right.READ, page_only: str = "", exact: bool = False) -> Callable[[Callable[[Context, dict[str, Any]], Any]], Callable[..., Any]]:
        return self._declare(name, what, Kind.READ, takes, needs, gives, right=right, page_only=page_only, exact=exact)

    def edit(self, name: str, what: str, *, takes: dict[str, Shape], needs: tuple[str, ...], restart: Restart = Restart.CORE,
             confirm: str = "", page_only: str = "", exact: bool = False) -> Callable[[Callable[[Context, Draft, dict[str, Any]], str]], Callable[..., Any]]:
        return self._declare(name, what, Kind.EDIT, takes, needs, CHANGE_MADE, right=Right.OWNER if page_only else Right.CHANGE, restart=restart,
                             confirm=confirm, page_only=page_only, exact=exact)

    def act(self, name: str, what: str, *, takes: dict[str, Shape], needs: tuple[str, ...], gives: Shape, right: Right = Right.CHANGE,
            restart: Restart = Restart.NONE, confirm: str = "", asks: str = "", asks_if: Callable[[dict[str, Any]], bool] | None = None, tells: Callable[[Context, dict[str, Any]], list[str]] | None = None, page_only: str = "", destructive: bool = False,
            ) -> Callable[[Callable[[Context, dict[str, Any]], Any]], Callable[..., Any]]:
        return self._declare(name, what, Kind.ACT, takes, needs, gives, right=right, restart=restart, confirm=confirm, asks=asks, asks_if=asks_if, tells=tells,
                             page_only=page_only, destructive=destructive)

    def _declare(self, name: str, what: str, kind: Kind, takes: dict[str, Shape] | None, needs: tuple[str, ...], gives: Shape,
                 **more: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def keep(run: Callable[..., Any]) -> Callable[..., Any]:
            self.add(Operation(name, what, kind, thing(takes or {}, needs=needs), gives, run=run, **more))
            return run
        return keep


_LINE = thing({"what": {"type": "string"}, "before": {"type": "string"}, "after": {"type": "string"}, "setting": {"type": "string"}})
_RESTART = thing({"core": {"type": "boolean"}, "satellites": {"type": "array", "items": {"type": "string"}}})
# What an EDIT gives once it is made: its entry in the history.
CHANGE_MADE = thing({
    "id": {"type": "string"}, "at": {"type": "number"}, "by": {"type": "string"}, "action": {"type": "string"}, "title": {"type": "string"},
    "changes": {"type": "array", "items": _LINE}, "widens": {"type": "array", "items": {"type": "string"}}, "restart": _RESTART,
    "undoes": {"type": "string"}, "undone_by": {"type": "string"}, "can_undo": {"type": "boolean"}})
# What every changing operation gives when it asks first.
QUESTION = thing({
    "number": {"type": "string", "description": "send this as confirm, with the same input, to do it"},
    "expires_in_s": {"type": "integer"}, "title": {"type": "string"}, "says": {"type": "string"},
    "changes": {"type": "array", "items": _LINE}, "widens": {"type": "array", "items": {"type": "string"}}, "restart": _RESTART,
    "warnings": {"type": "array", "items": {"type": "string"}}, "can_undo": {"type": "boolean"}})
