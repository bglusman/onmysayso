"""Typed messages for the client protocol (docs/interfaces/client-protocol.md).

Text frames are JSON objects with a ``type``; binary frames carry raw PCM16 LE mono audio and have no header.
``parse_client`` / ``parse_server`` validate strictly what a peer sent (types, ranges, enums) and ignore unknown
fields, so adding an optional field never breaks an older peer. Secrets: ``Hello.token`` is excluded from ``repr``.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
from collections.abc import Callable
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from onmysayso_protocol.version import BuildVersion, is_valid_commit, is_valid_date

PROTOCOL_VERSION = 1
SUPPORTED_VERSIONS = (1,)

CLIENT_KINDS = ("web", "ios", "watch", "satellite")
SATELLITE_KINDS = ("room_speaker", "computer", "matrix_call", "matrix_chat")
INPUTS = ("audio", "text", "game_timeout")
MODES = ("normal", "private", "off_the_record")  # least to most restrictive (same order as onmysayso_memory)
# A gateway's own ceiling for the speaker, sent with the turn: it lowers what the server grants and never raises it.
SPEAKER_LIMITS = ("teen", "restricted")
HINTS = ("normal", "private", "off_the_record", "guest", *SPEAKER_LIMITS)  # "normal" asks for nothing
NOTIFY_KINDS = ("timer", "announcement", "alarm", "reminder")
NOTIFY_STATES = ("playing", "dropped")  # what became of a household announcement on a satellite
DONE_REASONS = ("complete", "cancelled", "error")
AUDIO_FORMATS = ("pcm16le",)
UPLOAD_FORMAT = "pcm16le_16k"  # what a client may send: 16 kHz mono PCM16 little endian
SPEAKER_METHODS = ("account", "voice", "both")
SPEAKER_ROLES = ("adult", "teen", "child")
SPEAKER_STATES = ("identified", "unknown")
LISTENING_MODES = ("wake_word", "always")
TURN_SOURCES = ("wake", "followup")
LISTEN_SOURCES = ("wake", "button", "followup", "speech", "speaking")
SPEAKER_REASONS = ("identified", "demoted", "identify_refused")
FORGET_REASONS = ("removed", "no_memories", "refused", "unsupported_store")
STREAM_KINDS = ("music", "audiobook", "ebook", "radio")
STREAM_ACTIONS = ("pause", "resume", "stop", "volume")
STREAM_STATES = ("playing", "paused", "stopped", "ended", "error")
_STREAM_PATH = re.compile(r"/stream/[A-Za-z0-9_-]{20,128}")

ERROR_CODES = ("bad_message", "unsupported_protocol", "unauthorized", "too_large", "rate_limited", "busy",
               "turn_state", "no_audio", "internal")
# WebSocket close codes: 1000 normal, 1009 too big (standard); 44xx are ours (4000-4999 is the private range).
CLOSE_CODES = {"normal": 1000, "too_large": 1009, "bad_message": 4400, "unauthorized": 4401,
               "hello_timeout": 4408, "unsupported_protocol": 4426, "rate_limited": 4429}

# A room name is put into the chat model's instructions, so it must be a name and never a sentence.
ROOM_NAME_MAX_WORDS = 5
ROOM_NAME_MAX_CHARS = 40
_ROOM_NAME = re.compile(r"\w[\w '’\-]*")  # letters of any language; no punctuation that could end the sentence


def spoken_room_name(raw: str) -> str:
    return " ".join(raw.replace("_", " ").split())


def room_name_problem(raw: str) -> str | None:
    """Why the assistant is not told this room name, in words for the household; None when it is told (or there is none)."""
    name = spoken_room_name(raw)
    control = any(ord(c) < 32 or ord(c) == 127 or c in "\u0085\u2028\u2029" for c in raw)
    if not control and (not name or (len(name.split()) <= ROOM_NAME_MAX_WORDS and len(name) <= ROOM_NAME_MAX_CHARS
                                     and _ROOM_NAME.fullmatch(name))):
        return None
    return (f"the assistant is not told the room name: use at most {ROOM_NAME_MAX_WORDS} words and {ROOM_NAME_MAX_CHARS} characters, "
            "with only letters, digits, spaces, apostrophes, hyphens and underscores, starting with a letter or digit")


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
MAX_SPOKEN_QUESTION_CHARS = 200  # turn.start.spoken_question (only for a follow-up)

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


def _printable(name: str, limit: int) -> Check:
    def check(v: Any) -> str:
        if (not isinstance(v, str) or not 1 <= len(v) <= limit or not v.strip()
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in v)):
            raise _bad(name, f"expected a printable string of 1-{limit} chars")
        return v
    return check


_account = _printable("account", 128)
_room = _printable("room", 128)


def _unit_float(name: str) -> Check:
    def check(v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _bad(name, "expected a finite number in 0..1")
        out = float(v)
        if not (math.isfinite(out) and 0.0 <= out <= 1.0):
            raise _bad(name, "expected a finite number in 0..1")
        return out
    return check


def _nonneg_float(name: str) -> Check:
    def check(v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _bad(name, "expected a finite non-negative number")
        out = float(v)
        if not (math.isfinite(out) and out >= 0.0):
            raise _bad(name, "expected a finite non-negative number")
        return out
    return check


def _stream_path(v: Any) -> str:
    if not isinstance(v, str) or not _STREAM_PATH.fullmatch(v):
        raise _bad("url", "expected a relative /stream/<token> path without scheme, host or query")
    return v


def _features(v: Any) -> list[str]:
    if not isinstance(v, list) or len(v) > 32 or not all(isinstance(x, str) and 1 <= len(x) <= 32 for x in v):
        raise _bad("features", "expected a list of up to 32 short strings")
    return list(v)


def _stt_host(v: Any) -> str:
    if (not isinstance(v, str) or not 1 <= len(v) <= 253 or not v.isascii()
            or not re.fullmatch(r"[A-Za-z0-9._:\[\]-]+", v)):
        raise _bad("stt_host", "expected an ASCII hostname or IP address")
    if "[" in v or "]" in v:
        if not (v.startswith("[") and v.endswith("]")):
            raise _bad("stt_host", "expected an ASCII hostname or IP address")
        try:
            ipaddress.IPv6Address(v[1:-1])
        except ValueError:
            raise _bad("stt_host", "expected a valid IPv6 literal inside brackets") from None
    elif ":" in v:
        try:
            ipaddress.IPv6Address(v)
        except ValueError:
            raise _bad("stt_host", "expected a hostname or IP address without a port") from None
    return v


def _hints_list(field_name: str) -> Check:
    max_bytes = int(LIMITS["max_text_frame_bytes"])

    def check(v: Any) -> list[str]:
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and x.isprintable() for x in v):
            raise _bad(field_name, "expected a list of printable non-empty strings")
        total = 0
        for item in v:
            total += len(item.encode("utf-8"))
            if total > max_bytes:
                raise _bad(field_name, f"exceeds {max_bytes} bytes")
        return list(v)
    return check


def _inline_check(v: Any) -> InlineSpeakerCheck:
    if not isinstance(v, dict):
        raise _bad("speaker.check", "expected an object")
    score = _opt(_unit_float("speaker.check.score"))(v.get("score"))
    mixed = _bool("speaker.check.mixed")(v["mixed"]) if "mixed" in v else False
    return InlineSpeakerCheck(score=score, mixed=mixed)


def _names(v: Any) -> tuple[str, ...]:
    if not isinstance(v, list) or len(v) > MOST_NAMES:
        raise _bad("speaker.voice.saved", f"expected a list of up to {MOST_NAMES} names")
    return tuple(_name("speaker.voice.saved", x) for x in v)


def _name(field_name: str, v: Any) -> str:
    if not isinstance(v, str) or len(v) > 64 or not v.isprintable() or not v.strip():
        raise _bad(field_name, "expected a printable name of 1-64 chars")
    return v


def _voice(v: Any) -> SpeakerVoice:
    """Parse ``speaker.voice``; any malformed value fails closed to ``none`` / ``failed`` so it never looks unchecked."""
    try:
        return _parse_voice(v)
    except ProtocolError:
        return SpeakerVoice(how="none", why="failed")


def parse_voice_wire(v: Any) -> SpeakerVoice | None:
    """Parse an optional wire ``speaker.voice`` value; absent (``None``) stays ``None``, malformed fails closed."""
    return None if v is None else _voice(v)


def voice_is_assumed(voice: SpeakerVoice | None) -> bool:
    """True when a turn's voice does not prove who is speaking for high-harm actions or open confirmations.

    Only ``how == "voice"`` or ``how == "session"`` with ``alike is True`` proves it.
    ``None`` (no voice check: typed text, or a satellite with no voice recognition) and
    ``how == "none"`` with ``why == "nobody_saved"`` (nobody has a saved voice for that channel)
    stay as today. Every other value (``none``, ``name``, ``short_reply``, ``session`` without
    ``alike is True``, anything unknown or malformed) counts as assumed.
    """
    if voice is None:
        return False
    if voice.how == "voice":
        return False
    if voice.how == "session" and voice.alike is True:
        return False
    if voice.how == "none" and voice.why == "nobody_saved":
        return False
    return True


def _parse_voice(v: Any) -> SpeakerVoice:
    if not isinstance(v, dict):
        raise _bad("speaker.voice", "expected an object")
    how = _enum("speaker.voice.how", VOICE_HOW)(v.get("how"))
    alike = v.get("alike")
    if alike is not None and not isinstance(alike, bool):
        raise _bad("speaker.voice.alike", "expected a boolean")
    return SpeakerVoice(how=how, why=_opt(_enum("speaker.voice.why", VOICE_WHY))(v.get("why")),
                        nearest=None if v.get("nearest") is None else _name("speaker.voice.nearest", v["nearest"]),
                        saved=() if v.get("saved") is None else _names(v["saved"]),
                        alike=alike)


def _build_version(v: Any) -> BuildVersion:
    if not isinstance(v, dict):
        raise _bad("version", "expected an object")
    commit = v.get("commit")
    if not is_valid_commit(commit):
        raise _bad("version.commit", "expected 'unknown' or a lowercase hex sha of 7-40 chars")
    date = v.get("date")
    if date is not None and not is_valid_date(date):
        raise _bad("version.date", "expected YYYY-MM-DD")
    return BuildVersion(commit=commit, date=date)


def _speaker(v: Any) -> TurnSpeaker:
    if not isinstance(v, dict):
        raise _bad("speaker", "expected an object")
    if "account" not in v:
        raise _bad("speaker.account", "required")
    account = _account(v["account"])
    check = None if v.get("check") is None else _inline_check(v["check"])
    voice = parse_voice_wire(v.get("voice"))
    others = _opt(_bool("speaker.others_listening"))(v.get("others_listening"))
    company = _opt(_ident_check("speaker.company"))(v.get("company"))
    return TurnSpeaker(account=account, check=check, voice=voice, others_listening=others, company=company)


# ------------------------------------------------------------------------------------------------ messages


# ``hello.capabilities[SPEECH] = [HOSTED_SPEECH]``: this client speaks with a hosted voice. Only such a client is sent
# ``stays_home`` marks.
SPEECH, HOSTED_SPEECH = "speech", "hosted"


@dataclass(frozen=True)
class Hello:
    """First message from the client. The token is a paired-device token and never appears in a URL or a log."""
    protocol: int
    device_id: str
    token: str = field(repr=False)
    client_kind: str
    capabilities: dict[str, list[str]] = field(default_factory=dict)
    room: str | None = None
    watch: list[str] | None = None  # home players whose state this device asks to be told (``playback.state``)
    smoke: bool | None = None  # True: smoke check connection; receives only notifies created on this connection
    in_house: bool | None = None  # True: ``room`` is a room of the house and this device speaks in it (a satellite; never a chat or a call)
    version: BuildVersion | None = None  # optional running commit (short sha) and ISO date
    stt_host: str | None = None  # optional STT server host/IP used for stt_hints policy (never credentials or path)
    satellite_kind: str | None = None  # informational: which kind of satellite connected
    type: str = "hello"


@dataclass(frozen=True)
class InlineSpeakerCheck:
    score: float | None = None
    mixed: bool = False


MOST_NAMES = 64
VOICE_HOW = ("voice", "session", "short_reply", "name", "none")  # short_reply: from older devices
VOICE_WHY = ("too_short", "not_alike", "between_two", "nobody_saved", "failed")


@dataclass(frozen=True)
class SpeakerVoice:
    """How a device that several people share knows whose turn this is, or why it does not. For the assistant to say, never a right."""

    how: str
    why: str | None = None
    nearest: str | None = None
    saved: tuple[str, ...] = ()
    alike: bool | None = None


@dataclass(frozen=True)
class TurnSpeaker:
    account: str
    check: InlineSpeakerCheck | None = None
    voice: SpeakerVoice | None = None
    others_listening: bool | None = None  # True: the reply is also heard by somebody else in this call, as far as the call can tell
    company: str | None = None  # with ``others_listening``: an opaque name for who they are, the same only while they are


@dataclass(frozen=True)
class TurnStart:
    turn_id: str
    input: str
    text: str | None = None
    privacy_hint: str | None = None
    speaker: TurnSpeaker | None = None
    listening_mode: str | None = None  # gateway voice clients: the mode the call is in now (``always`` | ``wake_word``)
    reply_max_words: int | None = None  # voice clients: the most words the reply may take to speak (a ceiling, never a goal)
    turn_source: str | None = None  # voice clients: ``wake`` (after wake word/button) | ``followup`` (open listen window)
    spoken_question: str | None = None  # voice clients: last question spoken to the end (only when turn_source == "followup")
    playing: bool | None = None  # voice clients: True while a source of ``[while_playing]`` is playing, False when none
    type: str = "turn.start"


@dataclass(frozen=True)
class SpeakerIdentify:
    account: str
    method: str
    score: float | None = None
    introduced_role: str | None = None
    type: str = "speaker.identify"


@dataclass(frozen=True)
class SpeakerCheck:
    turn_id: str
    account: str
    score: float | None = None
    mixed: bool = False
    type: str = "speaker.check"


@dataclass(frozen=True)
class SpeakerRemove:
    """Gateway-only request to clear saved records for a voice-introduced account."""
    account: str
    type: str = "speaker.remove"


@dataclass(frozen=True)
class ListenStart:
    """The satellite started listening (wake word, button press, or follow-up window). Carries nothing that was said."""
    source: str | None = None
    type: str = "listen.start"


@dataclass(frozen=True)
class ListenEnd:
    """The satellite stopped listening for this turn or follow-up window. Carries nothing that was said."""
    type: str = "listen.end"


@dataclass(frozen=True)
class NotifyState:
    """What became of a household announcement: it began to play in the room, or it was dropped and nobody will hear it."""
    notify_id: str
    state: str
    type: str = "notify.state"


@dataclass(frozen=True)
class StreamState:
    """Satellite playback status and position report for a core-issued stream."""
    stream_id: str
    state: str
    position_s: float | None = None
    volume: int | None = None
    detail: str | None = None
    type: str = "stream.state"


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
    features: list[str] | None = None
    version: BuildVersion | None = None  # optional running commit (short sha) and ISO date
    stt_names: list[str] | None = None  # optional recognition bias names (policy-gated by stt_hints)
    stt_terms: list[str] | None = None  # optional recognition bias terms (policy-gated by stt_hints)
    english_replies: bool | None = None  # false: the core's answer language is not English; omitted: English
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
    interim: bool | None = None  # True: said while a tool runs, no part of the reply (not kept, not counted in its length)
    stays_home: bool | None = None  # True: this piece stays home, so a voice at home speaks it where there is one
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
    verbatim: bool | None = None  # True: a voice client speaks every word (a game ruling, a score, a correction)
    routed: bool | None = None  # set only on smoke checks: whether the decision router handled the turn
    ignored: bool | None = None  # True: satellite speech judged not addressed to the assistant; stop follow-up listening
    game_active: bool | None = None  # True: a game is under way in this room (arms hesitation countdown)
    program_running: bool | None = None  # True: a background program is running ("stop" goes to the core)
    type: str = "reply.done"


@dataclass(frozen=True)
class Notify:
    """Server-initiated, outside any turn. A timer carries ``label`` and ``duration_s``; ``text`` is always set."""
    kind: str
    notify_id: str
    text: str
    label: str | None = None
    duration_s: int | None = None
    household: bool | None = None  # True: room-wide household announcement (keep text intact; open no follow-up window)
    expires_in_s: int | None = None  # do not begin to speak it later than this after it arrived; then it is dropped
    stays_home: bool | None = None  # True: the words stay home, so a voice at home speaks them where there is one
    type: str = "notify"


@dataclass(frozen=True)
class SpeakerState:
    account: str
    state: str
    reason: str
    type: str = "speaker.state"


@dataclass(frozen=True)
class SpeakerRemoved:
    """Result of ``speaker.remove``: ``removed`` is True only when the core cleared the account's records safely."""
    account: str
    removed: bool
    reason: str
    type: str = "speaker.removed"


@dataclass(frozen=True)
class ListeningMode:
    """A gateway client is asked to change how it listens for the rest of this call (session state, never stored)."""
    turn_id: str
    mode: str
    type: str = "listening.mode"


@dataclass(frozen=True)
class PlaybackState:
    """Whether any player this device asked about in ``hello.watch`` is playing. Nothing else about the home is sent."""
    on: bool
    type: str = "playback.state"


@dataclass(frozen=True)
class ProgramState:
    """What a bare "stop" would be about: a background program or learning mode of this connection (``program_running``), and
    ``here``: something that the core plays in this room, which is anybody's to stop."""
    running: bool
    here: bool | None = None
    type: str = "program.state"


@dataclass(frozen=True)
class TurnActing:
    """This turn has begun to change something (a light, a timer, music): let it finish, do not ask for it again."""
    turn_id: str
    type: str = "turn.acting"


@dataclass(frozen=True)
class StreamPlay:
    """Start playing a core-proxied stream on this satellite. ``url`` is always a short-lived ``/stream/<token>`` path."""
    stream_id: str
    url: str
    kind: str
    title: str
    content_type: str | None = None
    seek_s: float | None = None
    volume: int | None = None
    type: str = "stream.play"


@dataclass(frozen=True)
class StreamControl:
    """Control a stream playing on this satellite."""
    stream_id: str
    action: str
    volume: int | None = None
    position_s: float | None = None
    type: str = "stream.control"


@dataclass(frozen=True)
class Error:
    code: str
    message: str
    fatal: bool = False
    turn_id: str | None = None
    type: str = "error"


ClientMessage = Hello | TurnStart | TurnEnd | TurnCancel | SpeakerIdentify | SpeakerCheck | SpeakerRemove | ListenStart | ListenEnd | NotifyState | StreamState
ServerMessage = (HelloOk | Mode | TranscriptPartial | TranscriptFinal | ReplyText | ReplyAudio | ReplyDone
                 | Notify | SpeakerState | SpeakerRemoved | ListeningMode | PlaybackState | ProgramState | TurnActing | StreamPlay | StreamControl | Error)

MAX_WATCHED = 8
# A media player, a soundbar's sensor of what is coming in (it says "no audio" when nothing is), or a binary sensor somebody named
# ``..._playing`` for any other signal. Not any entity: a device must not be able to ask about doors or who is home.
WATCHABLE = re.compile(r"media_player\.[a-z0-9_]{1,80}|sensor\.[a-z0-9_]{1,80}_audio_input_format|binary_sensor\.[a-z0-9_]{1,80}_playing")


def _watch(value: Any) -> list[str]:
    if (not isinstance(value, list) or not 0 < len(value) <= MAX_WATCHED
            or not all(isinstance(v, str) and WATCHABLE.fullmatch(v) for v in value)):
        raise ProtocolError("bad_message", "watch must list media players, audio input sensors or ..._playing binary sensors")
    return value


# type -> (class, {field: check}) ; fields not listed are absent from the wire. Required = no dataclass default.
_CLIENT: dict[str, tuple[type, dict[str, Check]]] = {
    "hello": (Hello, {"protocol": _int("protocol", 1, 1000), "device_id": _ident_check("device_id"),
                      "token": _token, "client_kind": _enum("client_kind", CLIENT_KINDS), "capabilities": _caps,
                      "satellite_kind": _opt(_enum("satellite_kind", SATELLITE_KINDS)),
                      "room": _opt(_room), "watch": _opt(_watch), "smoke": _opt(_bool("smoke")),
                      "in_house": _opt(_bool("in_house")), "version": _opt(_build_version),
                      "stt_host": _opt(_stt_host)}),
    "turn.start": (TurnStart, {"turn_id": _ident_check("turn_id"), "input": _enum("input", INPUTS),
                               "text": _opt(_text("text", int(LIMITS["max_text_chars"]))),
                               "privacy_hint": _opt(_enum("privacy_hint", HINTS)),
                               "speaker": _opt(_speaker),
                               "listening_mode": _opt(_enum("listening_mode", LISTENING_MODES)),
                               "reply_max_words": _opt(_int("reply_max_words", 5, 2000)),
                               "turn_source": _opt(_enum("turn_source", TURN_SOURCES)),
                               "spoken_question": _opt(_printable("spoken_question", MAX_SPOKEN_QUESTION_CHARS)),
                               "playing": _opt(_bool("playing"))}),
    "turn.end": (TurnEnd, {"turn_id": _ident_check("turn_id")}),
    "turn.cancel": (TurnCancel, {"turn_id": _opt(_ident_check("turn_id"))}),
    "speaker.identify": (SpeakerIdentify, {"account": _account, "score": _opt(_unit_float("score")),
                                           "method": _enum("method", SPEAKER_METHODS),
                                           "introduced_role": _opt(_enum("introduced_role", SPEAKER_ROLES))}),
    "speaker.check": (SpeakerCheck, {"turn_id": _ident_check("turn_id"), "account": _account,
                                     "score": _opt(_unit_float("score")), "mixed": _bool("mixed")}),
    "speaker.remove": (SpeakerRemove, {"account": _account}),
    "listen.start": (ListenStart, {"source": _opt(_enum("source", LISTEN_SOURCES))}),
    "listen.end": (ListenEnd, {}),
    "notify.state": (NotifyState, {"notify_id": _ident_check("notify_id"), "state": _enum("state", NOTIFY_STATES)}),
    "stream.state": (StreamState, {"stream_id": _ident_check("stream_id"), "state": _enum("state", STREAM_STATES),
                                   "position_s": _opt(_nonneg_float("position_s")), "volume": _opt(_int("volume", 0, 100)),
                                   "detail": _opt(_text("detail", 200))}),
}
_SERVER: dict[str, tuple[type, dict[str, Check]]] = {
    "playback.state": (PlaybackState, {"on": _bool("on")}),
    "program.state": (ProgramState, {"running": _bool("running"), "here": _opt(_bool("here"))}),
    "turn.acting": (TurnActing, {"turn_id": _ident_check("turn_id")}),
    "stream.play": (StreamPlay, {"stream_id": _ident_check("stream_id"), "url": _stream_path,
                                 "kind": _enum("kind", STREAM_KINDS), "title": _text("title", 200),
                                 "content_type": _opt(_text("content_type", 80)),
                                 "seek_s": _opt(_nonneg_float("seek_s")),
                                 "volume": _opt(_int("volume", 0, 100))}),
    "stream.control": (StreamControl, {"stream_id": _ident_check("stream_id"),
                                       "action": _enum("action", STREAM_ACTIONS),
                                       "volume": _opt(_int("volume", 0, 100)),
                                       "position_s": _opt(_nonneg_float("position_s"))}),
    "hello.ok": (HelloOk, {"protocol": _int("protocol", 1, 1000), "session": _ident_check("session"),
                           "user": _opt(_text("user", 64)), "mode": _enum("mode", MODES),
                           "guest": _bool("guest"), "child": _bool("child"), "limits": _limits,
                           "features": _opt(_features), "version": _opt(_build_version),
                           "stt_names": _opt(_hints_list("stt_names")), "stt_terms": _opt(_hints_list("stt_terms")),
                           "english_replies": _opt(_bool("english_replies"))}),
    "mode": (Mode, {"turn_id": _opt(_ident_check("turn_id")), "mode": _enum("mode", MODES),
                    "guest": _bool("guest"), "child": _bool("child")}),
    "transcript.partial": (TranscriptPartial, {"turn_id": _ident_check("turn_id"), "text": _text("text", 8000)}),
    "transcript.final": (TranscriptFinal, {"turn_id": _ident_check("turn_id"), "text": _text("text", 8000)}),
    "reply.text": (ReplyText, {"turn_id": _ident_check("turn_id"), "seq": _int("seq", 0, 10**9),
                               "delta": _text("delta", 8000), "interim": _opt(_bool("interim")),
                               "stays_home": _opt(_bool("stays_home"))}),
    "reply.audio": (ReplyAudio, {"turn_id": _ident_check("turn_id"), "format": _enum("format", AUDIO_FORMATS),
                                 "sample_rate": _int("sample_rate", 8000, 96000), "channels": _int("channels", 1, 1)}),
    "reply.done": (ReplyDone, {"turn_id": _ident_check("turn_id"), "reason": _enum("reason", DONE_REASONS),
                               "verbatim": _opt(_bool("verbatim")), "routed": _opt(_bool("routed")),
                               "ignored": _opt(_bool("ignored")), "game_active": _opt(_bool("game_active")),
                               "program_running": _opt(_bool("program_running"))}),
    "notify": (Notify, {"kind": _enum("kind", NOTIFY_KINDS), "notify_id": _ident_check("notify_id"),
                        "text": _text("text", 2000), "label": _opt(_text("label", 100)),
                        "duration_s": _opt(_int("duration_s", 0, 10**7)), "household": _opt(_bool("household")),
                        "expires_in_s": _opt(_int("expires_in_s", 0, 3600)),
                        "stays_home": _opt(_bool("stays_home"))}),
    "speaker.state": (SpeakerState, {"account": _account, "state": _enum("state", SPEAKER_STATES),
                                     "reason": _enum("reason", SPEAKER_REASONS)}),
    "speaker.removed": (SpeakerRemoved, {"account": _account, "removed": _bool("removed"),
                                           "reason": _enum("reason", FORGET_REASONS)}),
    "listening.mode": (ListeningMode, {"turn_id": _ident_check("turn_id"), "mode": _enum("mode", LISTENING_MODES)}),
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
    if isinstance(msg, TurnStart) and msg.input == "game_timeout" and msg.text is not None:
        raise _bad("text", "not permitted when input is 'game_timeout'")
    if isinstance(msg, TurnStart) and msg.spoken_question is not None and msg.turn_source != "followup":
        raise _bad("spoken_question", "only permitted when turn_source is 'followup'")
    return msg


def parse_server(text: str | bytes) -> ServerMessage:
    """What a client (or a test) does with a text frame from the server."""
    return _parse(text, _SERVER)


def _encode_value(v: Any) -> Any:
    if isinstance(v, BuildVersion):
        return {"commit": v.commit, **({"date": v.date} if v.date is not None else {})}
    if isinstance(v, TurnSpeaker):
        out: dict[str, Any] = {"account": v.account}
        if v.check is not None:
            out["check"] = _encode_value(v.check)
        if v.voice is not None:
            out["voice"] = _encode_value(v.voice)
        if v.others_listening is not None:
            out["others_listening"] = v.others_listening
        if v.company is not None:
            out["company"] = v.company
        return out
    if isinstance(v, SpeakerVoice):
        return {"how": v.how, **({"why": v.why} if v.why else {}), **({"nearest": v.nearest} if v.nearest else {}),
                **({"saved": list(v.saved)} if v.saved else {}), **({"alike": v.alike} if v.alike is not None else {})}
    if isinstance(v, InlineSpeakerCheck):
        out = {"mixed": v.mixed}
        if v.score is not None:
            out["score"] = v.score
        return out
    return v


def to_dict(msg: ClientMessage | ServerMessage) -> dict[str, Any]:
    """Wire form: ``type`` first, None fields omitted."""
    out: dict[str, Any] = {"type": msg.type}
    for f in fields(msg):
        v = getattr(msg, f.name)
        if f.name != "type" and v is not None:
            out[f.name] = _encode_value(v)
    return out


def encode(msg: ClientMessage | ServerMessage) -> str:
    return json.dumps(to_dict(msg), separators=(",", ":"), ensure_ascii=False)
