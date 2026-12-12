"""Typed messages for the client protocol (docs/interfaces/client-protocol.md).

Text frames are JSON objects with a ``type``; binary frames carry raw PCM16 LE mono audio and have no header.
``parse_client`` / ``parse_server`` validate strictly what a peer sent (types, ranges, enums) and ignore unknown
fields, so adding an optional field never breaks an older peer. Secrets: ``Hello.token`` is excluded from ``repr``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

PROTOCOL_VERSION = 1
SUPPORTED_VERSIONS = (1,)

CLIENT_KINDS = ("web", "ios", "watch", "satellite")
INPUTS = ("audio", "text")
MODES = ("normal", "private", "off_the_record")  # least to most restrictive (same order as librarian_memory)
HINTS = ("normal", "private", "off_the_record", "guest")  # a client may ask for more; "normal" asks for nothing
NOTIFY_KINDS = ("timer", "announcement")
DONE_REASONS = ("complete", "cancelled", "error")
AUDIO_FORMATS = ("pcm16le",)
UPLOAD_FORMAT = "pcm16le_16k"  # what a client may send: 16 kHz mono PCM16 little endian

ERROR_CODES = ("bad_message", "unsupported_protocol", "unauthorized", "too_large", "rate_limited", "busy",
               "turn_state", "no_audio", "internal")
# WebSocket close codes: 1000 normal, 1009 too big (standard); 44xx are ours (4000-4999 is the private range).
CLOSE_CODES = {"normal": 1000, "too_large": 1009, "bad_message": 4400, "unauthorized": 4401,
               "hello_timeout": 4408, "unsupported_protocol": 4426, "rate_limited": 4429}

# Defaults both sides apply; the server states its own in hello.ok.limits and a client must obey those.
LIMITS: dict[str, float] = {
    "hello_timeout_s": 5.0,        # connect to hello
    "max_text_frame_bytes": 16384,  # one JSON text frame
    "max_text_chars": 2000,         # turn.start.text
    "max_audio_frame_bytes": 65536,  # one binary frame (about 2 s of 16 kHz PCM16)
    "max_turn_audio_s": 60.0,       # per audio turn
    "max_control_per_s": 20,        # JSON messages per second after hello (burst of 2x)
    "max_audio_bytes_per_s": 96000,  # sustained upload; real time is 32000, so 3x covers bursts and catch-up
}

_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")  # used with fullmatch: "$" would accept a trailing newline


class ProtocolError(Exception):
    """A peer sent something the contract forbids. ``code`` is one of ERROR_CODES."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def tighten(derived: str, hint: str | None) -> str:
    """The mode after a client hint: the more restrictive of the two. A hint never lowers a mode."""
    if derived not in MODES:
        raise ValueError(f"unknown mode {derived!r}")
    if hint in MODES and MODES.index(hint) > MODES.index(derived):
        return hint
    return derived


# --------------------------------------------------------------------------------------------- validators

Check = Callable[[Any], Any]


def _bad(name: str, why: str) -> ProtocolError:
    return ProtocolError("bad_message", f"{name}: {why}")


def _ident(name: str, v: Any) -> str:
    if not isinstance(v, str) or not _ID.fullmatch(v):
        raise _bad(name, "expected 1-64 chars of A-Z a-z 0-9 . _ -")
    return v


def _enum(name: str, allowed: tuple[str, ...]) -> Check:
    def check(v: Any) -> str:
        if v not in allowed:
            raise _bad(name, f"expected one of {list(allowed)}")
        return v
    return check


def _text(name: str, limit: int) -> Check:
    def check(v: Any) -> str:
        if not isinstance(v, str) or len(v) > limit:
            raise _bad(name, f"expected a string of at most {limit} chars")
        return v
    return check


def _int(name: str, lo: int, hi: int) -> Check:
    def check(v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise _bad(name, f"expected an integer in {lo}..{hi}")
        return v
    return check


def _bool(name: str) -> Check:
    def check(v: Any) -> bool:
        if not isinstance(v, bool):
            raise _bad(name, "expected true or false")
        return v
    return check


def _ident_check(name: str) -> Check:
    return lambda v: _ident(name, v)


def _token(v: Any) -> str:
    if not isinstance(v, str) or not 1 <= len(v) <= 256:
        raise _bad("token", "expected a string of 1-256 chars")
    return v


def _caps(v: Any) -> dict[str, list[str]]:
    if not isinstance(v, dict):
        raise _bad("capabilities", "expected an object")
    out: dict[str, list[str]] = {}
    for k, val in v.items():
        if not isinstance(val, list) or len(val) > 16 or not all(isinstance(x, str) and len(x) <= 32 for x in val):
            raise _bad(f"capabilities.{k}", "expected a list of up to 16 short strings")
        out[str(k)] = list(val)
    return out


def _limits(v: Any) -> dict[str, float]:
    if not isinstance(v, dict) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values()):
        raise _bad("limits", "expected an object of numbers")
    return dict(v)


def _opt(check: Check) -> Check:
    return lambda v: None if v is None else check(v)


# ------------------------------------------------------------------------------------------------ messages


@dataclass(frozen=True)
class Hello:
    """First message from the client. The token is a paired-device token and never appears in a URL or a log."""
    protocol: int
    device_id: str
    token: str = field(repr=False)
    client_kind: str
    capabilities: dict[str, list[str]] = field(default_factory=dict)
    type: str = "hello"


@dataclass(frozen=True)
class TurnStart:
    turn_id: str
    input: str
    text: str | None = None
    privacy_hint: str | None = None
    type: str = "turn.start"


@dataclass(frozen=True)
class TurnEnd:
    turn_id: str
    type: str = "turn.end"


@dataclass(frozen=True)
class TurnCancel:
    turn_id: str | None = None  # omitted: whatever turn or reply is current
    type: str = "turn.cancel"


@dataclass(frozen=True)
class HelloOk:
    protocol: int
    session: str
    mode: str
    guest: bool
    child: bool
    user: str | None = None  # display name; absent for a guest
    limits: dict[str, float] = field(default_factory=dict)
    type: str = "hello.ok"


@dataclass(frozen=True)
class Mode:
    """The authoritative privacy state for a turn; send again if it tightens. The UI never shows less."""
    mode: str
    guest: bool
    child: bool
    turn_id: str | None = None
    type: str = "mode"


@dataclass(frozen=True)
class TranscriptPartial:
    turn_id: str
    text: str
    type: str = "transcript.partial"


@dataclass(frozen=True)
class TranscriptFinal:
    turn_id: str
    text: str
    type: str = "transcript.final"


@dataclass(frozen=True)
class ReplyText:
    turn_id: str
    seq: int
    delta: str
    type: str = "reply.text"


@dataclass(frozen=True)
class ReplyAudio:
    """Announces the binary frames that follow: raw PCM16 LE at ``sample_rate``, until reply.done."""
    turn_id: str
    format: str
    sample_rate: int
    channels: int = 1
    type: str = "reply.audio"


@dataclass(frozen=True)
class ReplyDone:
    turn_id: str
    reason: str = "complete"
    type: str = "reply.done"


@dataclass(frozen=True)
class Notify:
    """Server-initiated, outside any turn. A timer carries ``label`` and ``duration_s``; ``text`` is always set."""
    kind: str
    notify_id: str
    text: str
    label: str | None = None
    duration_s: int | None = None
    type: str = "notify"


@dataclass(frozen=True)
class Error:
    code: str
    message: str
    fatal: bool = False
    turn_id: str | None = None
    type: str = "error"


ClientMessage = Hello | TurnStart | TurnEnd | TurnCancel
ServerMessage = (HelloOk | Mode | TranscriptPartial | TranscriptFinal | ReplyText | ReplyAudio | ReplyDone
                 | Notify | Error)

# type -> (class, {field: check}) ; fields not listed are absent from the wire. Required = no dataclass default.
_CLIENT: dict[str, tuple[type, dict[str, Check]]] = {
    "hello": (Hello, {"protocol": _int("protocol", 1, 1000), "device_id": _ident_check("device_id"),
                      "token": _token, "client_kind": _enum("client_kind", CLIENT_KINDS), "capabilities": _caps}),
    "turn.start": (TurnStart, {"turn_id": _ident_check("turn_id"), "input": _enum("input", INPUTS),
                               "text": _opt(_text("text", int(LIMITS["max_text_chars"]))),
                               "privacy_hint": _opt(_enum("privacy_hint", HINTS))}),
    "turn.end": (TurnEnd, {"turn_id": _ident_check("turn_id")}),
    "turn.cancel": (TurnCancel, {"turn_id": _opt(_ident_check("turn_id"))}),
}
_SERVER: dict[str, tuple[type, dict[str, Check]]] = {
    "hello.ok": (HelloOk, {"protocol": _int("protocol", 1, 1000), "session": _ident_check("session"),
                           "user": _opt(_text("user", 64)), "mode": _enum("mode", MODES),
                           "guest": _bool("guest"), "child": _bool("child"), "limits": _limits}),
    "mode": (Mode, {"turn_id": _opt(_ident_check("turn_id")), "mode": _enum("mode", MODES),
                    "guest": _bool("guest"), "child": _bool("child")}),
    "transcript.partial": (TranscriptPartial, {"turn_id": _ident_check("turn_id"), "text": _text("text", 8000)}),
    "transcript.final": (TranscriptFinal, {"turn_id": _ident_check("turn_id"), "text": _text("text", 8000)}),
    "reply.text": (ReplyText, {"turn_id": _ident_check("turn_id"), "seq": _int("seq", 0, 10**9),
                               "delta": _text("delta", 8000)}),
    "reply.audio": (ReplyAudio, {"turn_id": _ident_check("turn_id"), "format": _enum("format", AUDIO_FORMATS),
                                 "sample_rate": _int("sample_rate", 8000, 96000), "channels": _int("channels", 1, 1)}),
    "reply.done": (ReplyDone, {"turn_id": _ident_check("turn_id"), "reason": _enum("reason", DONE_REASONS)}),
    "notify": (Notify, {"kind": _enum("kind", NOTIFY_KINDS), "notify_id": _ident_check("notify_id"),
                        "text": _text("text", 2000), "label": _opt(_text("label", 100)),
                        "duration_s": _opt(_int("duration_s", 0, 10**7))}),
    "error": (Error, {"code": _enum("code", ERROR_CODES), "message": _text("message", 500),
                      "fatal": _bool("fatal"), "turn_id": _opt(_ident_check("turn_id"))}),
}


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """One rule for repeated keys, at every nesting level: reject. Parsers disagree on which copy wins (first, last),
    and a message that two readers read differently is how a filter and its consumer part ways."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _parse(text: str | bytes, table: dict[str, tuple[type, dict[str, Check]]]) -> Any:
    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except (ValueError, RecursionError) as e:  # UnicodeDecodeError is a ValueError
        raise ProtocolError("bad_message", "not valid JSON") from e
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
        raise ProtocolError("bad_message", "expected a JSON object with a string 'type'")
    if obj["type"] not in table:
        raise ProtocolError("bad_message", f"unknown type {obj['type'][:40]!r}")
    cls, checks = table[obj["type"]]
    kwargs = {}
    for f in fields(cls):
        if f.name == "type":
            continue
        if f.name in obj:
            kwargs[f.name] = checks[f.name](obj[f.name])
        elif f.default is MISSING and f.default_factory is MISSING:
            raise _bad(f.name, "required")
    return cls(**kwargs)


def parse_client(text: str | bytes) -> ClientMessage:
    """What the server does with a text frame from a client."""
    msg = _parse(text, _CLIENT)
    if isinstance(msg, TurnStart) and msg.input == "text" and not (msg.text or "").strip():
        raise _bad("text", "required and non-empty when input is 'text'")
    return msg


def parse_server(text: str | bytes) -> ServerMessage:
    """What a client (or a test) does with a text frame from the server."""
    return _parse(text, _SERVER)


def to_dict(msg: ClientMessage | ServerMessage) -> dict[str, Any]:
    """Wire form: ``type`` first, None fields omitted."""
    out: dict[str, Any] = {"type": msg.type}
    for f in fields(msg):
        v = getattr(msg, f.name)
        if f.name != "type" and v is not None:
            out[f.name] = v
    return out


def encode(msg: ClientMessage | ServerMessage) -> str:
    return json.dumps(to_dict(msg), separators=(",", ":"), ensure_ascii=False)
