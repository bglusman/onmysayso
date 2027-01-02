"""The mock server: a plain ASGI app that speaks docs/interfaces/client-protocol.md with canned behaviour.

It enforces the contract the real core must: origin allowlist, no query string, token only in hello (compared in
constant time, never logged), size and rate limits, one turn at a time, and server-derived mode, guest and child
(a client hint can only tighten). It never calls a model, stores audio or text, or opens an outbound connection.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import mimetypes
import secrets
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Container, Coroutine, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from onmysayso_memory.memory import Privacy, most_restrictive
from onmysayso_protocol import messages as m
from onmysayso_protocol.version import BuildVersion, read_version
from web_client import mock_brain
from web_client.devices import Device, authenticate, mock_devices

log = logging.getLogger("web_client")
Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

STATIC = Path(__file__).with_name("static")
# The only files served, by URL path. No directory listing, no path joining from the request.
PAGES = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/worklet.js": "worklet.js",
         "/style.css": "style.css"}
PUBLIC_LIMITS = ("max_text_chars", "max_audio_frame_bytes", "max_turn_audio_s", "max_control_per_s")
SECURITY_HEADERS = [
    (b"content-security-policy", b"default-src 'self'; connect-src 'self'; img-src 'self' data:; "
                                 b"object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    (b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
    (b"permissions-policy", b"microphone=(self), camera=()"), (b"cache-control", b"no-store"),
]


# What a person can do something about, by the category of the core's `BrainError`.
WHY_NO_ANSWER = {
    "auth": "the chat model did not accept the key",
    "bad_request": "the chat model refused the request (is its name in the settings right?)",
    "quota": "the chat model account has run out of credit or quota",
    "rate_limited": "the chat model says it was asked too often",
    "region": "the chat model is not available in this region",
    "redirect": "the chat model address redirected the request",
    "server": "the chat model has a problem of its own",
    "timeout": "the chat model took too long",
    "network": "the chat model cannot be reached",
}


class InterimText(str):
    """A piece from ``brain.reply`` that is said while a tool runs and is no part of the reply (``reply.text.interim``)."""


class KeptHomeText(str):
    """A piece from ``brain.reply`` that a hosted voice is not to speak (``reply.text.stays_home``)."""


NO_HEARING = ('this core has no speech-to-text set up, so it cannot hear you: type instead '
              '(whoever runs it can add "stt" to the household settings)')
HELD_VOICE = "this was kept at home and the voice server is outside the house, so the answer is only written"
NO_VOICE = 'no voice is set up on this core, so the answer is only written (the "tts" setting)'


class Speech(Protocol):
    """How a real core hears and speaks for a client that sends sound. The mock server has no such thing."""

    @property
    def hears(self) -> bool: ...
    @property
    def stt_host(self) -> str | None: ...
    @property
    def speaks(self) -> bool: ...
    async def transcribe(self, pcm: bytes, names: Sequence[str] = (), terms: Sequence[str] = ()) -> str: ...
    def speak(self, pieces: AsyncIterator[str], *, english: bool = True) -> AsyncGenerator[tuple[int, bytes]]: ...
    async def report(self) -> tuple[str, str, list[str]]: ...


@dataclass
class Config:
    devices: dict[str, Device] = field(default_factory=mock_devices)
    allowed_origins: frozenset[str] = frozenset({"http://localhost:8765", "http://127.0.0.1:8765"})
    time_scale: float = 60.0      # a 2 minute timer fires after 2 s
    delay_s: float = 0.03         # pause between reply deltas, so streaming is visible
    hello_timeout_s: float = float(m.LIMITS["hello_timeout_s"])
    limits: dict[str, float] = field(default_factory=lambda: dict(m.LIMITS))
    clock: Callable[[], float] = time.monotonic
    transcriber: Callable[[int], str] = mock_brain.canned_transcript  # the mock only: audio bytes -> a made-up transcript
    brain: Any | None = None  # optional real brain hook; None keeps the canned mock behaviour
    speech: Speech | None = None  # what a real brain hears and speaks with; without it no audio turn is answered
    version: BuildVersion | None = field(default_factory=read_version)  # optional running commit/date sent in hello.ok


class Bucket:
    """Token bucket: ``rate`` per second, ``capacity`` burst."""

    def __init__(self, rate: float, capacity: float, clock: Callable[[], float]) -> None:
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.level, self.at = capacity, clock()

    def has(self, n: float = 1) -> bool:
        now = self.clock()
        self.level = min(self.capacity, self.level + (now - self.at) * self.rate)
        self.at = now
        return self.level >= n

    def take(self, n: float = 1) -> bool:
        if not self.has(n):
            return False
        self.level -= n
        return True


def origin_ok(headers: dict[bytes, bytes], allowed: frozenset[str]) -> bool:
    """No Origin (a native client) passes here and is held to the token; a browser's must be on the list."""
    origin = headers.get(b"origin")
    return origin is None or origin.decode("latin-1") in allowed


def _is_loopback_peer(client: Any) -> bool:
    """True only when ASGI ``scope['client']`` names a loopback IP address."""
    if not isinstance(client, (tuple, list)) or not client or not isinstance(client[0], str):
        return False
    host = client[0].strip()
    if host.startswith("::ffff:"):
        host = host[7:]
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class RefusedLogins:
    """Slows down guessing: after ten wrong tokens for a device, an address gets one try for it in six seconds. The others behind that
    address are not held up. Names that are no device count as one, or made-up names would push out the real entries.
    This machine is exempt, or a proxy on it that names no client would lock everybody out."""

    def __init__(self, clock: Callable[[], float], devices: Container[str]) -> None:
        self._clock, self._devices, self._left = clock, devices, dict[tuple[str, str | None], Bucket]()

    def _key(self, address: str, device_id: str) -> tuple[str, str | None]:
        return address, device_id if device_id in self._devices else None

    @staticmethod
    def _address(peer: Any) -> str | None:
        if _is_loopback_peer(peer) or not isinstance(peer, (tuple, list)) or not peer:
            return None
        try:
            ip = ipaddress.ip_address(str(peer[0]).split("%")[0])
        except ValueError:
            return str(peer[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip  # a proxy may write ::ffff:203.0.113.7
        return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)  # one IPv6 customer has a whole /64

    def blocked(self, peer: Any, device_id: str) -> bool:
        left = self._left.get(self._key(self._address(peer) or "", device_id))
        return left is not None and not left.has()

    def add(self, peer: Any, device_id: str) -> None:
        if (address := self._address(peer)) is None:
            return
        key = self._key(address, device_id)
        if key not in self._left and len(self._left) >= 1000:
            self._left.pop(next((k for k, b in self._left.items() if b.has()), next(iter(self._left))))  # one that holds nobody up first
        self._left.setdefault(key, Bucket(1 / 6, 10, self._clock)).take()


class Fatal(Exception):
    def __init__(self, code: str, detail: str, close: str | None = None) -> None:
        super().__init__(detail)
        self.code, self.detail, self.close = code, detail, close or code


@dataclass
class AudioTurn:
    turn_id: str
    hint: str | None
    n_bytes: int = 0
    pcm: bytearray = field(default_factory=bytearray)  # kept only for a real core to hear, and dropped with the turn
    last_partial: str | None = None
    speaker: m.TurnSpeaker | None = None


def _fit_hello_ok(msg: m.HelloOk, max_frame_bytes: int) -> m.HelloOk:
    """Trim ``stt_terms`` then ``stt_names`` so the encoded ``hello.ok`` never exceeds ``max_frame_bytes``."""
    if len(m.encode(msg).encode("utf-8")) <= max_frame_bytes:
        return msg
    names = list(msg.stt_names or ())
    terms = list(msg.stt_terms or ())

    def _build(n_len: int, t_len: int) -> m.HelloOk:
        return m.HelloOk(
            protocol=msg.protocol, session=msg.session, mode=msg.mode, guest=msg.guest, child=msg.child,
            user=msg.user, limits=msg.limits, features=msg.features, version=msg.version,
            stt_names=names[:n_len] or None, stt_terms=terms[:t_len] or None, english_replies=msg.english_replies,
        )

    def _fits(n_len: int, t_len: int) -> bool:
        return len(m.encode(_build(n_len, t_len)).encode("utf-8")) <= max_frame_bytes

    if _fits(len(names), 0):
        lo, hi = 0, len(terms)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _fits(len(names), mid):
                lo = mid
            else:
                hi = mid - 1
        return _build(len(names), lo)
    lo, hi = 0, len(names)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _fits(mid, 0):
            lo = mid
        else:
            hi = mid - 1
    return _build(lo, 0)


WATCH_EVERY_S = 5.0


class Connection:
    def __init__(
        self,
        cfg: Config,
        receive: Receive,
        send: Send,
        *,
        has_origin: bool = False,
        peer: Any = None,
        encrypted: bool = False,
        refused: RefusedLogins | None = None,
    ) -> None:
        self.cfg, self._receive, self._send = cfg, receive, send
        self.has_origin = has_origin
        self.peer, self.encrypted = peer, encrypted
        self.refused = refused or RefusedLogins(cfg.clock, cfg.devices)
        self.lock = asyncio.Lock()
        self.device: Device | None = None
        self.caps: dict[str, list[str]] = {}
        self.room: str | None = None
        self.smoke = False
        self.in_house = False  # a loudspeaker in ``room``, which is a room of the house
        self.watch: list[str] = []
        self.version: BuildVersion | None = None
        self.satellite_kind: str | None = None
        self.audio: AudioTurn | None = None
        self.capped: str | None = None  # turn_id whose audio hit the cap: later frames are dropped quietly
        self.reply_task: asyncio.Task[None] | None = None
        self.reply_turn: str | None = None
        self.timers: set[asyncio.Task[None]] = set()
        self.notify_n = 0
        self.sent_mode: tuple[str, bool, bool] | None = None  # the last mode message, to resend if it changes
        self._brain_connected = False
        lim = cfg.limits
        self.control = Bucket(lim["max_control_per_s"], 2 * lim["max_control_per_s"], cfg.clock)
        self.errors = Bucket(5, 40, cfg.clock)  # non-fatal errors: a peer that only errs is cut off
        self.upload = Bucket(lim["max_audio_bytes_per_s"], 2 * lim["max_audio_bytes_per_s"], cfg.clock)

    # ------------------------------------------------------------------------------------------ sending
    async def send_msg(self, msg: m.ServerMessage) -> None:
        async with self.lock:
            await self._send({"type": "websocket.send", "text": m.encode(msg)})

    async def send_stoppable(self, running: bool, here: bool) -> None:
        await self.send_msg(m.ProgramState(running=running, here=here))

    async def send_bytes(self, data: bytes) -> None:
        async with self.lock:
            await self._send({"type": "websocket.send", "bytes": data})

    async def error(self, code: str, detail: str, fatal: bool = False, turn_id: str | None = None,
                    count: bool = True) -> None:
        """Send an error. Peer-caused non-fatal errors are rate limited too: a flood ends the connection."""
        if count and not fatal and not self.errors.take():
            raise Fatal("rate_limited", "too many errors")
        await self.send_msg(m.Error(code, detail, fatal=fatal, turn_id=turn_id))

    # --------------------------------------------------------------------------------------------- hello
    async def handshake(self) -> Device:
        try:
            ev = await asyncio.wait_for(self._receive(), self.cfg.hello_timeout_s)
        except TimeoutError:
            raise Fatal("bad_message", "no hello in time", close="hello_timeout") from None
        if ev["type"] == "websocket.disconnect":
            raise ConnectionError
        raw = ev.get("text")
        if raw is None:
            raise Fatal("bad_message", "the first message must be a hello text frame")
        if len(raw.encode()) > self.cfg.limits["max_text_frame_bytes"]:
            raise Fatal("too_large", "frame too large")
        try:
            hello = m.parse_client(raw)
        except m.ProtocolError as e:
            raise Fatal("bad_message", e.detail) from None
        if not isinstance(hello, m.Hello):
            raise Fatal("bad_message", "the first message must be hello")
        if hello.protocol not in m.SUPPORTED_VERSIONS:
            raise Fatal("unsupported_protocol", f"supported versions: {list(m.SUPPORTED_VERSIONS)}")
        if self.refused.blocked(self.peer, hello.device_id):
            raise Fatal("rate_limited", "too many refused logins")
        dev = authenticate(self.cfg.devices, hello.device_id, hello.token)
        # A gateway speaks for several people, so its token and their words never cross a network in the clear.
        if dev is None or (dev.gateway and (self.has_origin or not (self.encrypted or _is_loopback_peer(self.peer)))):
            self.refused.add(self.peer, hello.device_id)
            log.info("auth refused")  # no device id, no token: a log line must not help guess either
            raise Fatal("unauthorized", "unknown device or wrong token")
        if (self.cfg.brain is not None and hasattr(self.cfg.brain, "refuse_connect")
                and (refusal := self.cfg.brain.refuse_connect(dev)) is not None):
            raise Fatal("unauthorized", refusal)
        self.device, self.caps = dev, hello.capabilities
        self.room = hello.room if dev.gateway else None
        self.told_no_voice = False
        # "!…" and "#…" are chat ids, which the assistant is never told as a room.
        if self.room and not self.room.startswith(("!", "#")) and (problem := m.room_name_problem(self.room)):
            log.warning("device %s: %s", dev.device_id, problem)
        self.smoke = bool(hello.smoke)
        self.in_house = self.room is not None and hello.in_house is True
        self.watch = list(hello.watch or []) if dev.gateway else []
        self.version = hello.version
        self.satellite_kind = hello.satellite_kind
        self.stt_host = hello.stt_host
        log.info("hello ok device=%s kind=%s", dev.device_id, hello.client_kind)  # client_kind is informational
        smoke_router = (
            [tag] if self.smoke and (tag := getattr(self.cfg.brain, "smoke_router_feature", lambda: None)()) else []
        )
        if self.smoke and dev.gateway and self.cfg.speech is not None:   # the check asks whether the web microphone works
            smoke_router.append(f"web_voice_{(await self.cfg.speech.report())[0]}")
        hints_fn = getattr(self.cfg.brain, "stt_hints_for", None)
        stt_names: list[str] = []
        stt_terms: list[str] = []
        if callable(hints_fn):
            raw_hints = hints_fn(dev.device_id, room=self.room, stt_host=hello.stt_host)
            if isinstance(raw_hints, tuple) and len(raw_hints) == 2:
                stt_names, stt_terms = raw_hints
        frame_limit = min(int(self.cfg.limits["max_text_frame_bytes"]), int(m.LIMITS["max_text_frame_bytes"]))
        newcomers: list[str] = []
        if kind := getattr(self.cfg.brain, "voice_newcomer_default_kind", None):
            manage = "_manage" if getattr(self.cfg.brain, "voice_newcomers_can_manage", False) else ""
            newcomers = [f"voice_newcomers_{kind}{manage}"]  # one feature for both
        hello_ok = _fit_hello_ok(m.HelloOk(
            protocol=1, session="s-" + secrets.token_hex(4), mode=dev.default_mode, guest=dev.guest,
            child=dev.child, user=dev.user, limits={k: int(self.cfg.limits[k]) for k in PUBLIC_LIMITS},
            features=["speaker_attestation", "voice_session", "smoke_check",
                      *(["debug_log"] if getattr(self.cfg.brain, "saves_requests", False) else []),
                      *(["announce_ha_only"] if getattr(self.cfg.brain, "announce_ha_only", False) else []),
                      *newcomers,
                      # Only to a client with a hosted voice, which keeps to the voice at home without it.
                      *(["stays_home"] if getattr(self.cfg.brain, "marks_stays_home", False)
                        and m.HOSTED_SPEECH in ((hello.capabilities or {}).get(m.SPEECH) or ()) else []),
                      *getattr(self.cfg.brain, "router_features", ()),
                      *smoke_router]
            if dev.gateway else None,
            version=self.cfg.version,
            stt_names=stt_names or None,
            stt_terms=stt_terms or None,
            english_replies=None if getattr(self.cfg.brain, "english_replies", True) else False), frame_limit)
        await self.send_msg(hello_ok)
        if self.cfg.brain is not None:
            self._brain_connected = True
            if hasattr(self.cfg.brain, "on_connect"):
                await self.cfg.brain.on_connect(dev, self)
        return dev

    # ------------------------------------------------------------------------------------- derive state
    def derive(self, hint: str | None, text: str = "") -> tuple[str, bool, bool]:
        """(mode, guest, child), derived here. The hint is the only client input and can only tighten."""
        assert self.device is not None
        privacy = Privacy(device_mode=self.device.default_mode)
        mode = most_restrictive(privacy.resolve(text), m.tighten(self.device.default_mode, hint))
        # A speaker limit is a gateway's; from any other device it asks for less, which here means a guest turn.
        lowered = hint == "guest" or (not self.device.gateway and hint in m.SPEAKER_LIMITS)
        return mode, self.device.guest or lowered, self.device.child

    async def send_mode(self, turn_id: str | None, state: tuple[str, bool, bool]) -> None:
        self.sent_mode = state
        await self.send_msg(m.Mode(state[0], state[1], state[2], turn_id=turn_id))

    # --------------------------------------------------------------------------------------- main loop
    async def run(self) -> None:
        try:
            await self.handshake()
        except ConnectionError:
            return
        watcher = (asyncio.create_task(self.watch_players())
                   if self.watch and hasattr(self.cfg.brain, "any_playing") else None)
        try:
            while True:
                ev = await self._receive()
                if ev["type"] == "websocket.disconnect":
                    return
                if ev.get("text") is not None:
                    await self.on_text(ev["text"])
                elif ev.get("bytes") is not None:
                    await self.on_audio(ev["bytes"])
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            await self.shutdown()

    async def watch_players(self) -> None:
        """Tells a voice device when a player it named starts or stops playing. Three failed reads count as not playing."""
        brain = self.cfg.brain
        if brain is None:
            return
        sent, failed = None, 0
        while True:
            try:
                if hasattr(brain, "any_playing_for") and self.device is not None:
                    playing = await brain.any_playing_for(self.device, self.watch)
                else:
                    playing = await brain.any_playing(self.watch)
            except Exception as e:  # noqa: BLE001 - one bad read must not leave the device believing the last state for good
                log.warning("reading what is playing failed: %s", type(e).__name__)
                playing = None
            failed = failed + 1 if playing is None else 0
            on = playing if playing is not None else (False if failed >= 3 else sent)
            if on is not None and on != sent:
                await self.send_msg(m.PlaybackState(on))
                sent = on
            await asyncio.sleep(WATCH_EVERY_S)

    async def shutdown(self) -> None:
        for t in [*self.timers, *([self.reply_task] if self.reply_task else [])]:
            t.cancel()
        await asyncio.gather(*self.timers, *([self.reply_task] if self.reply_task else []), return_exceptions=True)
        if self._brain_connected and self.cfg.brain is not None and self.device is not None:
            self._brain_connected = False
            if hasattr(self.cfg.brain, "on_disconnect"):
                self.cfg.brain.on_disconnect(self.device, self)

    async def on_text(self, raw: str) -> None:
        if len(raw.encode()) > self.cfg.limits["max_text_frame_bytes"]:
            raise Fatal("too_large", "frame too large")
        if not self.control.take():
            raise Fatal("rate_limited", "too many messages")
        try:
            msg = m.parse_client(raw)
        except m.ProtocolError as e:
            await self.error(e.code, e.detail)
            return
        if isinstance(msg, m.TurnStart):
            await self.on_turn_start(msg)
        elif isinstance(msg, m.TurnEnd):
            await self.on_turn_end(msg)
        elif isinstance(msg, m.TurnCancel):
            await self.on_cancel(msg)
        elif isinstance(msg, (m.SpeakerIdentify, m.SpeakerCheck, m.SpeakerRemove)):
            if (self.device is None or not self.device.gateway
                    or self.cfg.brain is None or not hasattr(self.cfg.brain, "on_speaker_message")):
                await self.error("bad_message", f"unknown type {msg.type!r}", turn_id=None)
            else:
                await self.cfg.brain.on_speaker_message(self.device, self, msg)
        elif isinstance(msg, (m.ListenStart, m.ListenEnd, m.NotifyState, m.StreamState)):
            if isinstance(msg, m.StreamState):
                if self.cfg.brain is not None and hasattr(self.cfg.brain, "on_stream_state"):
                    await self.cfg.brain.on_stream_state(self.device, self, msg)
            elif self.device is None or not self.device.gateway:
                await self.error("bad_message", f"unknown type {msg.type!r}", turn_id=None)
            elif isinstance(msg, m.NotifyState):
                if self.cfg.brain is not None and hasattr(self.cfg.brain, "on_notify_state"):
                    await self.cfg.brain.on_notify_state(self.device, self, msg)
            elif isinstance(msg, m.ListenStart) and self.cfg.brain is not None and hasattr(self.cfg.brain, "on_listen_start"):
                await self.cfg.brain.on_listen_start(self.device, self, msg.source)
            elif isinstance(msg, m.ListenEnd) and self.cfg.brain is not None and hasattr(self.cfg.brain, "on_listen_end"):
                await self.cfg.brain.on_listen_end(self.device, self)
        else:
            await self.error("bad_message", "hello is only valid once", turn_id=None)

    @property
    def busy(self) -> bool:
        return self.audio is not None or self.reply_turn is not None

    async def on_turn_start(self, msg: m.TurnStart) -> None:
        if self.busy:
            await self.error("busy", "a turn is already in progress", turn_id=msg.turn_id)
            return
        if msg.input == "game_timeout" and (
            self.device is None or not self.device.gateway or self.cfg.brain is None
            or not hasattr(self.cfg.brain, "game_timeout") or msg.speaker is None
        ):
            await self.error("bad_message", "game timeout requires an authenticated gateway", turn_id=msg.turn_id)
            return
        self.capped = None
        speaker = msg.speaker if (self.device is not None and self.device.gateway) else None
        if (self.device is not None and self.device.gateway
                and self.cfg.brain is not None and hasattr(self.cfg.brain, "on_turn_start")):
            await self.cfg.brain.on_turn_start(self.device, self, msg.turn_id, speaker)
        if msg.input == "text":
            assert msg.text is not None
            self.start_reply(msg.turn_id, msg.text, msg.privacy_hint, speaker=speaker,
                             voice=(msg.listening_mode, msg.reply_max_words, msg.turn_source, msg.spoken_question, msg.playing))
            return
        if msg.input == "game_timeout":
            self.start_reply(msg.turn_id, "", msg.privacy_hint, speaker=speaker, game_timeout=True)
            return
        await self.send_mode(msg.turn_id, self.derive(msg.privacy_hint))
        self.audio = AudioTurn(msg.turn_id, msg.privacy_hint, speaker=speaker)

    async def on_audio(self, data: bytes) -> None:
        if len(data) > self.cfg.limits["max_audio_frame_bytes"]:
            raise Fatal("too_large", "audio frame too large")
        if not self.upload.take(len(data)):
            raise Fatal("rate_limited", "audio arriving too fast")
        if self.capped is not None:
            return
        turn = self.audio
        if turn is None:
            await self.error("turn_state", "audio outside an audio turn")
            return
        if len(data) % 2:
            await self.error("bad_message", "audio frames hold whole 16-bit samples", turn_id=turn.turn_id)
            return
        turn.n_bytes += len(data)
        if self.cfg.brain is not None:
            turn.pcm += data
        if turn.n_bytes > self.cfg.limits["max_turn_audio_s"] * 32000:
            await self.error("too_large", "turn audio limit reached; ending the turn", turn_id=turn.turn_id)
            self.capped = turn.turn_id
            await self.finish_audio(turn)
            return
        partial = mock_brain.partial_for(turn.n_bytes) if self.cfg.brain is None else None
        if partial and partial != turn.last_partial:
            turn.last_partial = partial
            await self.send_msg(m.TranscriptPartial(turn.turn_id, partial))

    async def on_turn_end(self, msg: m.TurnEnd) -> None:
        turn = self.audio
        if turn is None or turn.turn_id != msg.turn_id:
            if self.capped == msg.turn_id:
                self.capped = None
                return
            await self.error("turn_state", "no such audio turn", turn_id=msg.turn_id)
            return
        await self.finish_audio(turn)

    async def finish_audio(self, turn: AudioTurn) -> None:
        self.audio = None
        if turn.n_bytes == 0:
            await self.end_unanswered(turn.turn_id, "no_audio", "the turn had no audio")
            return
        if self.cfg.brain is None:
            self.start_reply(
                turn.turn_id, self.cfg.transcriber(turn.n_bytes), turn.hint, already_moded=True, speaker=turn.speaker
            )
            return
        if self.cfg.speech is None or not self.cfg.speech.hears:
            await self.end_unanswered(turn.turn_id, "internal", NO_HEARING)
            return
        self.reply_turn = turn.turn_id  # busy, and cancellable, while it is being heard
        self.reply_task = asyncio.create_task(self.hear(turn, self.cfg.speech))

    async def end_unanswered(self, turn_id: str, code: str, detail: str) -> None:
        """An audio turn that gave no words to answer."""
        await self.error(code, detail, turn_id=turn_id)
        await self.send_msg(m.ReplyDone(turn_id, "error"))
        if self.cfg.brain is not None and self.device is not None and hasattr(self.cfg.brain, "on_listen_end"):
            await self.cfg.brain.on_listen_end(self.device, self)
        if self.cfg.brain is not None and self.device is not None and hasattr(self.cfg.brain, "on_turn_done"):
            await self.cfg.brain.on_turn_done(self.device, self)

    async def hear(self, turn: AudioTurn, speech: Speech) -> None:
        """A real core: the sound to words, then the same reply as for typed words, spoken as well."""
        assert self.device is not None
        try:
            hints_for = getattr(self.cfg.brain, "stt_hints_for", None)
            names, terms = hints_for(self.device.device_id, room=self.room, stt_host=speech.stt_host, heard_by_core=True) if hints_for else ([], [])
            text = await speech.transcribe(bytes(turn.pcm), names, terms)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - a broken speech server must end the turn visibly, not hang the page
            text = None
            log.error("speech-to-text failed: %s", type(e).__name__)
        if text:
            await self.reply(turn.turn_id, text, turn.hint, already_moded=True, speaker=turn.speaker, spoken=True)
            return
        self.reply_turn = None
        if text is None:
            await self.end_unanswered(turn.turn_id, "internal", "the speech-to-text server did not answer")
        else:
            await self.end_unanswered(turn.turn_id, "no_audio", "no speech was heard")

    async def on_cancel(self, msg: m.TurnCancel) -> None:
        cur = self.audio.turn_id if self.audio else self.reply_turn if self.busy else None
        if cur is None:
            return  # nothing to cancel
        if msg.turn_id is not None and msg.turn_id != cur:
            await self.error("turn_state", "no such turn", turn_id=msg.turn_id)
            return
        self.audio, self.capped = None, None
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
            await asyncio.gather(self.reply_task, return_exceptions=True)
        self.reply_turn = None
        await self.send_msg(m.ReplyDone(cur, "cancelled"))
        if self.cfg.brain is not None and self.device is not None and hasattr(self.cfg.brain, "on_turn_done"):
            await self.cfg.brain.on_turn_done(self.device, self)

    # ------------------------------------------------------------------------------------------- reply
    def start_reply(
        self,
        turn_id: str,
        text: str,
        hint: str | None,
        already_moded: bool = False,
        speaker: m.TurnSpeaker | None = None,
        game_timeout: bool = False,
        voice: tuple[str | None, int | None, str | None, str | None, bool | None] = (None, None, None, None, None),
    ) -> None:
        self.reply_turn = turn_id
        self.reply_task = asyncio.create_task(
            self.reply(turn_id, text, hint, already_moded, speaker, game_timeout, voice))

    async def reply(
        self,
        turn_id: str,
        text: str,
        hint: str | None,
        already_moded: bool,
        speaker: m.TurnSpeaker | None = None,
        game_timeout: bool = False,
        voice: tuple[str | None, int | None, str | None, str | None, bool | None] = (None, None, None, None, None),
        spoken: bool = False,
    ) -> None:
        if self.cfg.brain is not None:
            if game_timeout:
                await self._reply_game_timeout(turn_id, hint, speaker)
                return
            await self._reply_brain(turn_id, text, hint, already_moded, speaker, voice, spoken)
            return
        timer = mock_brain.timer_request(text)
        try:
            if not already_moded:
                await self.send_mode(turn_id, self.derive(hint))
            await self.send_msg(m.TranscriptFinal(turn_id, text))
            after = self.derive(hint, text)  # the spoken phrase ("off the record") is judged on the final text
            if after != self.sent_mode:
                await self.send_mode(turn_id, after)
            for i, delta in enumerate(mock_brain.reply_chunks(mock_brain.reply_for(text, after[1], timer))):
                await self.send_msg(m.ReplyText(turn_id, i, delta))
                await asyncio.sleep(self.cfg.delay_s)
            if "pcm16le" in self.caps.get("audio_out", []):
                await self.send_msg(m.ReplyAudio(turn_id, "pcm16le", mock_brain.TONE_RATE))
                for frame in mock_brain.frames(mock_brain.tone_pcm()):
                    await self.send_bytes(frame)
                    await asyncio.sleep(0)
            self.reply_turn = None  # free before the client can see reply.done and start the next turn
            await self.send_msg(m.ReplyDone(turn_id, "complete"))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - a bug here must end the turn visibly, not hang the page
            log.error("reply failed: %s", type(e).__name__)
            self.reply_turn = None
            await self.error("internal", "the mock failed to answer", turn_id=turn_id, count=False)
            await self.send_msg(m.ReplyDone(turn_id, "error"))
        else:
            if timer:
                self.schedule_timer(*timer)

    async def _reply_game_timeout(
        self, turn_id: str, hint: str | None, speaker: m.TurnSpeaker | None,
    ) -> None:
        assert self.device is not None and self.cfg.brain is not None and speaker is not None
        try:
            state = self.derive(hint)
            await self.send_mode(turn_id, state)
            result = await self.cfg.brain.game_timeout(
                conn=self, device=self.device, turn_id=turn_id, mode=state[0],
                guest=state[1], child=state[2], speaker=speaker, privacy_hint=hint,
            )
            if result:
                await self.send_msg(m.ReplyText(turn_id, 0, result, stays_home=True if isinstance(result, KeptHomeText) else None))
            self.reply_turn = None
            tf = getattr(self.cfg.brain, "take_turn_flags", None)
            ga, pr = tf(speaker.account, turn_id) if tf else (False, False)
            await self.send_msg(m.ReplyDone(turn_id, "complete", verbatim=True if result else None,
                                            game_active=bool(ga), program_running=bool(pr)))
        except (asyncio.CancelledError, ConnectionError):
            raise
        except Exception as e:  # noqa: BLE001 - timeout failures must not strand the client turn
            log.error("game timeout failed: %s", type(e).__name__)
            self.reply_turn = None
            await self.error("internal", "the game timeout failed", turn_id=turn_id, count=False)
            await self.send_msg(m.ReplyDone(turn_id, "error"))
        finally:
            if hasattr(self.cfg.brain, "on_turn_done"):
                await self.cfg.brain.on_turn_done(self.device, self)

    async def _reply_brain(
        self,
        turn_id: str,
        text: str,
        hint: str | None,
        already_moded: bool,
        speaker: m.TurnSpeaker | None = None,
        voice: tuple[str | None, int | None, str | None, str | None, bool | None] = (None, None, None, None, None),
        spoken: bool = False,
    ) -> None:
        assert self.device is not None and self.cfg.brain is not None
        aloud: _Aloud | None = None
        try:
            if not already_moded:
                await self.send_mode(turn_id, self.derive(hint))
            await self.send_msg(m.TranscriptFinal(turn_id, text))
            after = self.derive(hint, text)  # the spoken phrase ("off the record") is judged on the final text
            if after != self.sent_mode:
                await self.send_mode(turn_id, after)
            mode, guest, child = after
            assert self.device is not None
            self.standing_mode = m.tighten(self.device.default_mode, hint) != "normal"  # set, whatever was also said
            seq = 0
            extra: dict[str, Any] = {}
            if self.device.gateway:
                extra = {"speaker": speaker, "privacy_hint": hint, **{
                    k: v for k, v in zip(("listening_mode", "reply_max_words", "turn_source", "spoken_question", "playing"), voice, strict=True)
                    if v is not None
                }}
            stream = self.cfg.brain.reply(
                conn=self, device=self.device, turn_id=turn_id, text=text,
                mode=mode, guest=guest, child=child, **extra,
            )
            speech = self.cfg.speech if spoken else None  # typed turns are never read aloud
            self.core_heard_host = speech.stt_host if speech is not None else None
            self.hold_speech = False  # the brain says, before its first words, whether they may be spoken
            if speech is not None and speech.speaks and "pcm16le" in self.caps.get("audio_out", []):
                aloud = _Aloud(self, turn_id, speech)
            try:
                async for delta in stream:
                    if delta:
                        interim = True if isinstance(delta, InterimText) else None
                        await self.send_msg(m.ReplyText(turn_id, seq, str(delta), interim=interim,
                                                        stays_home=True if isinstance(delta, KeptHomeText) else None))
                        seq += 1
                        if aloud is not None and self.hold_speech:
                            await aloud.stop()  # nothing has been given to it: these are the first words
                            aloud = speech = None
                            await self.error("internal", HELD_VOICE, turn_id=turn_id, count=False)
                        if aloud is not None:
                            aloud.add(str(delta))
            finally:
                await stream.aclose()
            if aloud is not None:
                if not await aloud.finish():
                    await self.error("internal", "the voice server did not answer, so the answer is only written",
                                     turn_id=turn_id, count=False)
            elif speech is not None and not speech.speaks and not self.told_no_voice:
                self.told_no_voice = True  # once is enough: every answer after it is written too
                await self.error("internal", NO_VOICE, turn_id=turn_id, count=False)
            self.reply_turn = None  # free before the client can see reply.done and start the next turn
            verbatim = getattr(self.cfg.brain, "take_verbatim", None)
            take_routed = getattr(self.cfg.brain, "take_routed", None) if self.smoke else None
            take_ignored = getattr(self.cfg.brain, "take_ignored", None)
            acct = speaker.account if speaker is not None else None
            tf = getattr(self.cfg.brain, "take_turn_flags", None)
            ga, pr = tf(acct, turn_id) if tf else (False, False)
            is_ignored = bool(take_ignored and take_ignored(acct, turn_id))
            await self.send_msg(m.ReplyDone(
                turn_id, "complete",
                verbatim=True if verbatim and verbatim(acct, turn_id) else None,
                routed=take_routed(acct, turn_id) if take_routed else None,
                ignored=True if is_ignored else None,
                game_active=bool(ga), program_running=bool(pr),
            ))
            if is_ignored and hasattr(self.cfg.brain, "on_listen_end"):
                await self.cfg.brain.on_listen_end(self.device, self)
            if (hasattr(self.cfg.brain, "refuse_connect")
                    and (refusal := self.cfg.brain.refuse_connect(self.device)) is not None):
                await self.error("unauthorized", refusal, fatal=True, turn_id=None, count=False)
                await self._send({"type": "websocket.close", "code": 1008})
                return
        except (asyncio.CancelledError, ConnectionError):
            raise
        except Exception as e:  # noqa: BLE001 - a brain failure must end the turn visibly, not close the socket
            log.error("reply failed: %s", type(e).__name__)
            if aloud is not None:
                await aloud.stop()  # no sound may follow reply.done
            self.reply_turn = None
            why = "the turn took too long" if isinstance(e, TimeoutError) else WHY_NO_ANSWER.get(str(getattr(e, "category", "")), "")   # the kind of failure only, never the exception's own words
            await self.error("internal", "the brain failed to answer" + (f": {why}" if why else ""), turn_id=turn_id, count=False)
            await self.send_msg(m.ReplyDone(turn_id, "error"))
            if hasattr(self.cfg.brain, "on_turn_done"):
                await self.cfg.brain.on_turn_done(self.device, self)
        else:
            if hasattr(self.cfg.brain, "on_turn_done"):
                await self.cfg.brain.on_turn_done(self.device, self)
        finally:
            if aloud is not None:
                await aloud.stop()

    def schedule_timer(self, seconds: int, spoken: str) -> None:
        self.notify_n += 1
        nid = f"n-{self.notify_n}"
        task = asyncio.create_task(self.fire(nid, seconds, spoken))
        self.timers.add(task)
        task.add_done_callback(self.timers.discard)

    async def fire(self, nid: str, seconds: int, spoken: str) -> None:
        await asyncio.sleep(max(0.01, seconds / self.cfg.time_scale))
        await self.send_msg(m.Notify("timer", nid, f"Your {spoken} timer is done.", duration_s=seconds))


class _Aloud:
    """Speaks a reply while its text is still arriving, as ``reply.audio`` and frames."""

    def __init__(self, conn: Connection, turn_id: str, speech: Speech) -> None:
        self._pieces: asyncio.Queue[str | None] = asyncio.Queue()
        self._task = asyncio.create_task(self._run(conn, turn_id, speech))

    async def _run(self, conn: Connection, turn_id: str, speech: Speech) -> bool:
        async def pieces() -> AsyncIterator[str]:
            while (piece := await self._pieces.get()) is not None:
                yield piece

        announced = 0  # the rate the page was told, from the first sound
        sound = speech.speak(pieces(), english=getattr(conn.cfg.brain, "english_replies", True))
        try:
            async for rate, chunk in sound:
                if not announced:
                    await conn.send_msg(m.ReplyAudio(turn_id, "pcm16le", rate))
                    announced = rate
                elif rate != announced:
                    raise ValueError("the text-to-speech server changed its rate within a reply")
                await conn.send_bytes(chunk)
        except Exception as e:  # noqa: BLE001 - the words are on the page: a broken voice must not lose the turn
            log.error("speaking failed: %s", type(e).__name__)
            return False
        finally:
            await sound.aclose()
        return True

    def add(self, piece: str) -> None:
        self._pieces.put_nowait(piece)

    async def finish(self) -> bool:
        """All of the reply has been given; True once it has all been sent as sound."""
        self._pieces.put_nowait(None)
        return await self._task

    async def stop(self) -> None:
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


# ----------------------------------------------------------------------------------------------- the app


def create_app(cfg: Config | None = None) -> Callable[[Scope, Receive, Send], Coroutine[Any, Any, None]]:
    cfg = cfg or Config()
    refused = RefusedLogins(cfg.clock, cfg.devices)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            while True:
                ev = await receive()
                kind = ev["type"].split(".")[1]
                if kind == "startup" and cfg.brain is not None and hasattr(cfg.brain, "startup"):
                    await cfg.brain.startup()
                elif kind == "shutdown" and cfg.brain is not None and hasattr(cfg.brain, "shutdown"):
                    await cfg.brain.shutdown()
                await send({"type": f"lifespan.{kind}.complete"})
                if ev["type"] == "lifespan.shutdown":
                    return
        elif scope["type"] == "http":
            await http(scope, send, receive=receive, brain=cfg.brain)
        elif scope["type"] == "websocket":
            await websocket(scope, receive, send)

    async def websocket(scope: Scope, receive: Receive, send: Send) -> None:
        headers = {k.lower(): v for k, v in scope["headers"]}
        if scope["path"] != "/ws" or scope["query_string"] or not origin_ok(headers, cfg.allowed_origins):
            await receive()  # websocket.connect
            await send({"type": "websocket.close", "code": 1008})  # before accept: HTTP 403
            return
        await receive()  # websocket.connect
        await send({"type": "websocket.accept"})
        conn = Connection(cfg, receive, send, has_origin=b"origin" in headers, peer=scope.get("client"),
                          encrypted=scope.get("scheme") == "wss", refused=refused)
        try:
            await conn.run()
        except Fatal as f:
            try:
                await conn.error(f.code, f.detail, fatal=True)
            finally:
                await send({"type": "websocket.close", "code": m.CLOSE_CODES.get(f.close, 1008)})
        except ConnectionError:
            pass
        finally:
            await conn.shutdown()

    return app


async def http(scope: Scope, send: Send, *, receive: Receive | None = None, brain: Any | None = None) -> None:
    method = scope["method"]
    path = scope["path"]
    if scope.get("query_string"):  # never echoed: a token that landed in a URL must not come back in a page or log
        status, body, extra = 400, b"query strings are not accepted", []
    elif method not in ("GET", "HEAD"):
        status, body, extra = 405, b"method not allowed", [(b"allow", b"GET, HEAD")]
    elif path.startswith("/stream/"):
        stream_key = path.removeprefix("/stream/")
        opener = getattr(brain, "open_stream", None) if brain is not None else None
        opened = await asyncio.to_thread(opener, stream_key) if (opener is not None and stream_key and "/" not in stream_key) else None
        if opened is None:
            status, body, extra = 404, b"not found", []
        else:
            ctype, src = opened
            headers = [
                (b"content-type", ctype.encode("latin-1", "replace")),
                (b"cache-control", b"no-store"),
                (b"x-content-type-options", b"nosniff"),
                (b"referrer-policy", b"no-referrer"),
            ]
            if method == "HEAD":
                src.close()
                await send({"type": "http.response.start", "status": 200, "headers": headers})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
                return
            disc_task: asyncio.Task[bool] | None = None
            disconnected = False

            async def _wait_disconnect() -> bool:
                assert receive is not None
                while True:
                    msg = await receive()
                    if msg.get("type") == "http.disconnect":
                        return True
                    await asyncio.sleep(0)  # whoever answers at once must not keep the sound from being sent

            if receive is not None:
                disc_task = asyncio.create_task(_wait_disconnect())
            try:
                await send({"type": "http.response.start", "status": 200, "headers": headers})
                it = iter(src.iter_chunks())
                while True:
                    if disc_task is not None and disc_task.done():
                        disconnected = True
                        break
                    chunk_task = asyncio.create_task(asyncio.to_thread(next, it, None))
                    if disc_task is not None:
                        done, _ = await asyncio.wait({chunk_task, disc_task}, return_when=asyncio.FIRST_COMPLETED)
                        if disc_task in done:
                            disconnected = True
                            src.close()
                            chunk_task.cancel()
                            await asyncio.gather(chunk_task, return_exceptions=True)
                            break
                        chunk = chunk_task.result()
                    else:
                        chunk = await chunk_task
                    if chunk is None:
                        break
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
                if not disconnected:
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
            except (OSError, ConnectionError):
                pass
            finally:
                if disc_task is not None and not disc_task.done():
                    disc_task.cancel()
                    await asyncio.gather(disc_task, return_exceptions=True)
                src.close()
            return
    else:
        name = PAGES.get(path)
        if name is None:
            status, body, extra = 404, b"not found", []
        else:
            body = (STATIC / name).read_bytes()
            ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
            status, extra = 200, [(b"content-type", f"{ctype}; charset=utf-8".encode())]
    headers = [(b"content-length", str(len(body)).encode()), *SECURITY_HEADERS, *extra]
    if not any(k == b"content-type" for k, _ in headers):
        headers.append((b"content-type", b"text/plain; charset=utf-8"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": b"" if method == "HEAD" else body})
