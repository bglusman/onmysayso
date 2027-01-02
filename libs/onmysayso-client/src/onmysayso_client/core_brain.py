"""CoreBrain: gateway WebSocket client of ``core-py``.

One WebSocket connection per ``(room, account)``, opened lazily on the account's first turn and closed when the
speaker leaves. The core owns identity, policy, history, memory and tools; ``history`` passed into ``reply()`` is
ignored. Speaks the client protocol v1 over ``aiohttp``. Logs only ids, hashed account prefixes, scores, outcomes, and error types — never utterance or
reply text, clear account strings, or tokens.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import logging
import ssl
from collections.abc import Callable, Collection
from typing import Any

from urllib.parse import urlsplit, urlunsplit

import aiohttp
from onmysayso_protocol import messages as m
from onmysayso_protocol.version import BuildVersion, is_valid_commit, is_valid_date, read_version
from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.speakerid.policy import Tier, voice_account
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.transport.access import access_for
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE
from onmysayso_voice.transport.types import (
    KeptHomeLine,
    StreamSinkAdapter,
    StreamUrlAdapter,
    Transport,
    TransportCapabilities,
    TurnCheck,
    VoicePermit,
)

from onmysayso_client.settings import CoreConfig, ip_on_house_network
from onmysayso_client.stream_player import DEFAULT_REPORT_INTERVAL_S, SampleSink, StreamPlayer

log = logging.getLogger("onmysayso_client.core_brain")

DEFAULT_MAX_TEXT_FRAME_BYTES = 16384
_WS_MAX_MSG_BYTES = 65536

SPOKEN_ERRORS: dict[str, str] = {
    "core_down": "I can't reach the On My Say-So core right now.",
    "core_error": "Sorry, the On My Say-So core had trouble answering that.",
    "core_old": "The On My Say-So core needs an update before I can answer here.",
    "not_identified": "I couldn't verify your account with the On My Say-So core.",
}


# Called with (account, kind, text, label, duration_s) when the core announces something outside a turn.
NotifySink = Callable[[str, str, str, str | None, int | None], None]
# Called with (account, notify id, text, how many seconds it may wait) for a household announcement.
HouseholdNotifySink = Callable[[str, str, str, int | None], None]
# Optional direct-URL stream handler (e.g. ESPHome media player that fetches HTTP URLs itself).
StreamUrlPlayHandler = Callable[[str, str, str, str, float | None, int | None], None]
StreamUrlControlHandler = Callable[[str, str, int | None], None]


def is_loopback_url(url: str) -> bool:
    """True when ``url`` points to localhost or a loopback IP address (unreachable by an external hardware device)."""
    host = (urlsplit(url).hostname or "").strip().lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def stream_http_url(ws_url: str, path: str, *, base_url: str | None = None) -> str:
    """Resolve a validated relative ``/stream/<token>`` path against ``base_url`` (if set) or the core's WebSocket URL."""
    if base_url:
        parsed = urlsplit(base_url)
        return urlunsplit((parsed.scheme.lower(), parsed.netloc, path, "", ""))
    parsed = urlsplit(ws_url)
    scheme = "https" if parsed.scheme.lower() == "wss" else "http"
    return urlunsplit((scheme, parsed.netloc, path, "", ""))


class CoreProtocolError(RuntimeError):
    """Raised when the core does not advertise required gateway features (e.g. ``speaker_attestation``)."""


class _CoreConnectionError(RuntimeError):
    """Transport failure or malformed/oversize server frame on a core connection."""


class _CoreRefusedError(_CoreConnectionError):
    """The core explicitly refused this device (for example, its place is past its ``until`` date)."""


class _CoreNotIdentifiedError(RuntimeError):
    """The core refused ``speaker.identify`` for this account."""


def account_tag(account: str) -> str:
    """First 12 hex chars of SHA-256 of ``account`` for privacy-preserving logs."""
    return hashlib.sha256(account.encode("utf-8")).hexdigest()[:12]


def _require_local_peer(response: Any) -> None:
    connection = getattr(response, "connection", None)
    transport = getattr(connection, "transport", None)
    peer = transport.get_extra_info("peername") if transport is not None else None
    try:
        if peer is None:
            raise ValueError("no peer address")
        address = ipaddress.ip_address(peer[0])
    except (ValueError, TypeError, IndexError):
        raise _CoreConnectionError("core WebSocket peer address unavailable") from None
    if not ip_on_house_network(address):
        raise _CoreConnectionError("core WebSocket peer is outside the house network")


FULL_CAPS = access_for(Tier.ADULT, None).caps
_ROLE_RANK: dict[str | None, int] = {None: 0, "child": 1, "teen": 2, "adult": 3}


def _is_role_lowering(current_role: str | None, last_sent: str | None) -> bool:
    return _ROLE_RANK.get(current_role, 0) < _ROLE_RANK.get(last_sent, 0)


def _limit_for(access: TurnAccess) -> str | None:
    """The ceiling to send with the turn: the core grants an attested account its own, so what [participants] (or this
    voice) withholds has to travel with the turn."""
    if access.caps & FULL_CAPS == FULL_CAPS:
        return None
    return "teen" if access.profile == "teen" else "restricted"


def apply_capabilities(
    brain: Any,
    caps: TransportCapabilities,
    *,
    disabled: Collection[str] = (),
) -> dict[str, list[str]]:
    """Turn declared ``TransportCapabilities`` (minus ``disabled``) into ``Hello.capabilities`` and wire ``brain``."""
    off = {str(x).strip().lower() for x in disabled}
    if caps.stream is not None and "stream" not in off:
        if isinstance(caps.stream, StreamUrlAdapter):
            brain.set_stream_url_handlers(caps.stream.play, caps.stream.control)
            brain.set_stream_sink(None)
            if caps.stream.bind_state is not None:
                caps.stream.bind_state(brain.stream_url_state)
        elif isinstance(caps.stream, StreamSinkAdapter):
            brain.set_stream_url_handlers(None, None)
            brain.set_stream_sink(caps.stream.sink)
        else:
            raise TypeError(f"unsupported stream capability adapter: {type(caps.stream).__name__}")
        return {"audio_out": ["stream"]}
    if caps.stream is not None and "stream" in off:
        log.warning("stream playback disabled by device setting ([core] disable_capabilities)")
    if isinstance(caps.stream, StreamUrlAdapter) and caps.stream.bind_state is not None:
        caps.stream.bind_state(None)
    brain.set_stream_url_handlers(None, None)
    brain.set_stream_sink(None)
    return {}


def _stream_hello_caps(
    stream_player: StreamPlayer | None,
    stream_url_play: StreamUrlPlayHandler | None,
    disabled: Collection[str] = (),
) -> dict[str, list[str]]:
    off = {str(x).strip().lower() for x in disabled}
    if (stream_player is not None or stream_url_play is not None) and "stream" not in off:
        return {"audio_out": ["stream"]}
    return {}


class _CoreClient:
    """One persistent gateway WebSocket connection for one ``(room, account)`` pair."""

    def __init__(
        self,
        cfg: CoreConfig,
        token: str,
        room: str,
        account: str,
        get_session: Any,
        records_all: bool = True,
        smoke: bool = False,
        in_house: bool = False,
        watch: tuple[str, ...] = (),
        on_playback: Callable[[bool], None] | None = None,
        is_playing: Callable[[], bool] | None = None,
        stream_player: StreamPlayer | None = None,
        stream_url_play: StreamUrlPlayHandler | None = None,
        stream_url_control: StreamUrlControlHandler | None = None,
        hello_caps: dict[str, list[str]] | None = None,
        version: BuildVersion | None = None,
        stt_host: str | None = None,
        on_stt_hints: Callable[[tuple[str, ...], tuple[str, ...]], Any] | None = None,
        satellite_kind: str | None = None,
        role_for: Callable[[], str | None] | None = None,
    ) -> None:
        self._watch, self._on_playback, self._is_playing = watch, on_playback, is_playing
        self._version = version if version is not None else read_version()
        self._stt_host = stt_host.strip() if isinstance(stt_host, str) and stt_host.strip() else None
        self._on_stt_hints = on_stt_hints
        self.speaks_hosted = False  # this client says what it is given with a hosted voice
        self.on_marks: Callable[[bool], None] = lambda _marks: None  # told by each hello.ok whether the core marks
        self.english_replies = True  # the core's answer language, from hello.ok
        self.stt_names: tuple[str, ...] = ()
        self.stt_terms: tuple[str, ...] = ()
        self._satellite_kind = satellite_kind
        self.core_version: BuildVersion | None = None
        self._stream_player = stream_player
        self._stream_url_play = stream_url_play
        self._stream_url_control = stream_url_control
        self._hello_caps: dict[str, list[str]] = (
            {k: list(v) for k, v in hello_caps.items()}
            if hello_caps is not None
            else _stream_hello_caps(stream_player, stream_url_play, cfg.disable_capabilities)
        )
        self._stream_task: asyncio.Task[None] | None = None
        self._url_played_s = 0.0
        self._url_since: float | None = None  # how long the device has played its address, and since when it does now
        self._url_tick: asyncio.TimerHandle | None = None
        self.stream_id = ""  # the stream this connection was last told to play
        self.stream_loop: asyncio.AbstractEventLoop | None = None  # where its reports are sent from: the player has a thread of its own
        self._in_house = in_house
        self._cfg = cfg
        self._records_all = records_all
        self._smoke = smoke
        self._token = token
        self._room = room
        self._account = account
        self._get_session = get_session
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._turn_lock = asyncio.Lock()
        self._listen_lock = asyncio.Lock()
        self._listening = False
        self.plays_here = False  # the core plays something in this room
        self._state_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._forget_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._turn_q: asyncio.Queue[dict[str, Any] | None] | None = None
        self._active_turn_id: str | None = None
        self._turn_seq = 0
        self._last_turn_id: str | None = None
        self._demoted = False
        self._identified = False
        self._role_for = role_for
        self._sent_introduced_role: str | None = None
        self._listening_frame: tuple[str, str] | None = None  # (turn_id, mode) from a ``listening.mode`` frame
        self.listening_request: str | None = None  # set once a turn completes; taken by ``CoreBrain.take_listening_mode``
        self._limit: str | None = "restricted"  # until a turn says otherwise
        self._max_text_bytes = DEFAULT_MAX_TEXT_FRAME_BYTES
        self.notify_sink: NotifySink | None = None  # where a ``notify`` frame goes (the voice core speaks it into the call)
        self.household_notify_sink: HouseholdNotifySink | None = None  # room-wide household announcements
        self._reports: set[asyncio.Task[None]] = set()
        self._seen_notify: list[str] = []  # recent notify ids: a repeated delivery is spoken once
        self.core_saves_requests = False  # the core keeps a debug log of what is said
        self.keeps_no_sound = False  # the core's setting for this device is off the record: none of its sound is recorded
        self.knows_voice_sessions = False  # the core knows a turn that is only taken for the person recognized a moment ago
        self.knows_smoke_check = False  # the core honours hello.smoke and keeps household timers off this connection
        self.announce_ha_only = False  # the core announces timers only through Home Assistant (no websocket notify)
        self.voice_newcomers_can_manage = False  # household setting: voice-introduced people may introduce/change/forget others
        self.voice_newcomer_most: str | None = None  # household setting: the most they count as; None: the core does not say
        self.router_features: tuple[str, ...] = ()
        self.web_voice: str | None = None  # on smoke checks: on, text_only, off or down; None when the core does not say
        self.on_connected: Callable[[], None] | None = None
        self.last_verbatim = False  # the last completed turn's reply must be spoken whole (``reply.done.verbatim``)
        self._done_verbatim = False
        self.last_flags: tuple[bool, bool] | None = (False, False)  # (game_active, program_running); None: older core
        self._done_flags: tuple[bool, bool] | None = (False, False)
        self.last_routed: bool | None = None  # on smoke checks: whether the decision router handled the last turn
        self._done_routed: bool | None = None
        self.last_ignored = False  # the last completed turn was judged not addressed; stop follow-up listening
        self._done_ignored = False
        self.acting = False  # the turn being answered is changing something (``turn.acting``)

    @property
    def last_turn_id(self) -> str | None:
        return self._last_turn_id

    async def close(self) -> None:
        self._listening = self.plays_here = False
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
            await asyncio.gather(self._stream_task, return_exceptions=True)
        self._stream_task = None
        if self._url_tick is not None:
            self._url_tick.cancel()
        ws = self._ws
        self._ws = None
        if ws is not None and not ws.closed:
            with contextlib.suppress(aiohttp.ClientError, OSError):
                await ws.close()
        task = self._reader_task
        self._reader_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _drain_state_q(self) -> None:
        while not self._state_q.empty():
            try:
                self._state_q.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def read_mode(self) -> None:
        """Hello and nothing else, to hear how this device is set (``keeps_no_sound``)."""
        await self._connect_and_identify(identify=False)

    async def _connect_and_identify(self, check: TurnCheck | None = None, *, identify: bool = True) -> None:
        await self.close()
        self._identified = False
        self._sent_introduced_role = None
        self.last_flags = (False, False)
        self._done_flags = (False, False)
        self._max_text_bytes = DEFAULT_MAX_TEXT_FRAME_BYTES
        self._drain_state_q()

        session: aiohttp.ClientSession = self._get_session()
        timeout_s = self._cfg.connect_timeout_s
        # A context of our own: a session handed to us may have its certificate checks off.
        ws = await asyncio.wait_for(
            session.ws_connect(self._cfg.url, ssl=ssl.create_default_context(), max_msg_size=_WS_MAX_MSG_BYTES, autoping=True,
                               heartbeat=self._cfg.heartbeat_s),
            timeout=timeout_s,
        )
        try:
            # aiohttp can follow redirects during the WebSocket handshake.
            # Check before sending the gateway token, including for injected
            # sessions that do not have our redirect-rejection trace.
            response = getattr(ws, "_response", None)
            if response is None or getattr(response, "history", None) is None or response.history:
                raise _CoreConnectionError("redirected or unverifiable WebSocket handshake")
            if not self._cfg.url.lower().startswith("wss:"):  # with wss the certificate has said who this is
                _require_local_peer(response)
            caps = {k: list(v) for k, v in self._hello_caps.items()}
            if self.speaks_hosted:
                caps[m.SPEECH] = [m.HOSTED_SPEECH]
            hello = m.Hello(protocol=1, device_id=self._cfg.device_id, token=self._token,
                            client_kind="satellite", capabilities=caps, room=self._room or None, watch=list(self._watch) or None,
                            smoke=True if self._smoke else None, in_house=True if self._in_house else None,
                            version=self._version, stt_host=self._stt_host, satellite_kind=self._satellite_kind)
            await asyncio.wait_for(ws.send_str(m.encode(hello)), timeout=timeout_s)

            raw_msg = await asyncio.wait_for(ws.receive(), timeout=timeout_s)
            if raw_msg.type != aiohttp.WSMsgType.TEXT:
                raise _CoreConnectionError("expected text hello.ok frame")
            raw_text = raw_msg.data
            if len(raw_text.encode("utf-8")) > self._max_text_bytes:
                raise _CoreConnectionError("oversize hello.ok frame")
            try:
                data = json.loads(raw_text)
            except ValueError as exc:
                raise _CoreConnectionError("malformed JSON in hello.ok") from exc
            if not isinstance(data, dict):
                raise _CoreConnectionError("hello.ok must be an object")
            if data.get("type") == "error":
                msg = str(data.get("message") or "").strip()
                if data.get("code") == "unauthorized" and msg and msg != "unknown device or wrong token":
                    raise _CoreRefusedError(msg)
                raise _CoreConnectionError(f"hello rejected: {data.get('code')}")
            if data.get("type") != "hello.ok":
                raise _CoreConnectionError("expected hello.ok")

            raw_ver = data.get("version")
            if isinstance(raw_ver, dict) and is_valid_commit(raw_ver.get("commit")):
                ver_date = raw_ver.get("date")
                self.core_version = BuildVersion(
                    commit=raw_ver["commit"],
                    date=ver_date if is_valid_date(ver_date) else None,
                )
            else:
                self.core_version = None
            features = data.get("features")
            if not isinstance(features, list) or "speaker_attestation" not in features:
                raise CoreProtocolError("core does not support speaker attestation (upgrade core-py)")
            if self._smoke and "smoke_check" not in features:
                raise CoreProtocolError("core does not advertise smoke_check (upgrade and restart core-py)")
            saves = "debug_log" in features
            if saves and not self.core_saves_requests and not self._records_all:
                log.warning("the core saves what is said for debugging, but this device does not save how everyone sounded: "
                            "a problem heard here cannot be replayed (%s and %s=%s turn it on)", DIR_ENV, ACCOUNT_ENV, EVERYONE)
            self.core_saves_requests = saves
            self.knows_voice_sessions = "voice_session" in features
            self.on_marks("stays_home" in features)
            self.keeps_no_sound = data.get("mode") == "off_the_record"
            self.knows_smoke_check = "smoke_check" in features
            self.announce_ha_only = "announce_ha_only" in features
            # One feature says both. A core that does not name the kind lets nobody introduced by voice manage others.
            self.voice_newcomer_most, self.voice_newcomers_can_manage = None, False
            for kind in ("child", "teen", "adult"):  # most protective first
                manages = f"voice_newcomers_{kind}_manage" in features
                if manages or f"voice_newcomers_{kind}" in features:
                    self.voice_newcomer_most, self.voice_newcomers_can_manage = kind, manages
                    break
            self.router_features = tuple(
                f for f in features
                if f in ("router_hosted", "router_local", "router_timers", "router_off", "router_none")
            )
            self.web_voice = next((f.removeprefix("web_voice_") for f in features if str(f).startswith("web_voice_")), None)
            self.english_replies = data.get("english_replies") is not False
            raw_names, raw_terms = data.get("stt_names"), data.get("stt_terms")
            self.stt_names = tuple(x for x in raw_names if isinstance(x, str)) if isinstance(raw_names, list) else ()
            self.stt_terms = tuple(x for x in raw_terms if isinstance(x, str)) if isinstance(raw_terms, list) else ()
            if self._on_stt_hints is not None:
                self._on_stt_hints(self.stt_names, self.stt_terms)
            if self.on_connected is not None:
                self.on_connected()

            limits = data.get("limits")
            if isinstance(limits, dict):
                lim_text = limits.get("max_text_frame_bytes")
                if isinstance(lim_text, (int, float)) and not isinstance(lim_text, bool) and lim_text >= 256:
                    self._max_text_bytes = min(int(lim_text), _WS_MAX_MSG_BYTES)
        except BaseException:  # also when the turn it was for is called off meanwhile
            await ws.close()
            raise

        if not identify:
            await ws.close()
            return
        self._ws = ws
        self._reader_task = asyncio.create_task(self._reader(ws))
        role = self._role_for() if self._role_for is not None else None
        if check is not None and not check.mixed and check.score is not None and check.score >= self._cfg.reidentify_min_score:
            ok = await self._identify(score=check.score, method="voice", timeout_s=timeout_s, introduced_role=role)
        else:
            ok = await self._identify(score=None, method="account", timeout_s=timeout_s, introduced_role=role)
        if not ok:
            await self.close()
            raise _CoreNotIdentifiedError("speaker.identify refused")

    async def _identify(
        self,
        *,
        score: float | None,
        method: str,
        timeout_s: float,
        introduced_role: str | None = None,
    ) -> bool:
        ws = self._ws
        if ws is None or ws.closed:
            raise _CoreConnectionError("socket not open for identify")
        self._drain_state_q()
        frame = m.SpeakerIdentify(account=self._account, score=score, method=method, introduced_role=introduced_role)
        await asyncio.wait_for(ws.send_str(m.encode(frame)), timeout=timeout_s)
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            rem = deadline - asyncio.get_running_loop().time()
            if rem <= 0:
                raise TimeoutError("timed out waiting for speaker.state")
            item = await asyncio.wait_for(self._state_q.get(), timeout=rem)
            if item is None:
                raise _CoreConnectionError("connection closed during speaker.identify")
            if item.get("type") == "error":
                raise _CoreConnectionError(f"error during speaker.identify: {item.get('code')}")
            if item.get("type") == "speaker.state" and item.get("account") == self._account:
                state = item.get("state")
                reason = item.get("reason")
                if state == "identified" and reason != "identify_refused":
                    self._identified = True
                    self._demoted = False
                    self._sent_introduced_role = introduced_role
                    log.info(
                        "core identify acct=%s method=%s score=%s outcome=identified",
                        account_tag(self._account),
                        method,
                        score,
                    )
                    return True
                log.warning(
                    "core identify acct=%s method=%s score=%s outcome=%s",
                    account_tag(self._account),
                    method,
                    score,
                    reason,
                )
                return False

    async def _reader(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg.type == aiohttp.WSMsgType.TEXT:
                    raw = msg.data
                    if len(raw.encode("utf-8")) > self._max_text_bytes:
                        log.warning("core oversize frame acct=%s: closing", account_tag(self._account))
                        await ws.close()
                        return
                    try:
                        data = json.loads(raw)
                    except ValueError:
                        log.warning("core malformed JSON frame acct=%s: closing", account_tag(self._account))
                        await ws.close()
                        return
                    if not isinstance(data, dict) or not isinstance(data.get("type"), str):
                        log.warning("core invalid frame shape acct=%s: closing", account_tag(self._account))
                        await ws.close()
                        return
                    if not self._dispatch_server_msg(data):
                        log.warning("core malformed message acct=%s: closing", account_tag(self._account))
                        await ws.close()
                        return
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.ERROR,
                ):
                    return
                else:
                    log.warning("core unexpected frame type=%s acct=%s: closing", msg.type, account_tag(self._account))
                    await ws.close()
                    return
        except asyncio.CancelledError:
            raise
        except (aiohttp.ClientError, OSError) as exc:
            log.warning("core reader error acct=%s: %s", account_tag(self._account), type(exc).__name__)
        finally:
            if self._ws is ws:
                self._ws = None
            self._state_q.put_nowait(None)
            self._forget_q.put_nowait(None)
            if self._turn_q is not None:
                self._turn_q.put_nowait(None)

    def _dispatch_server_msg(self, data: dict[str, Any]) -> bool:
        mtype = data["type"]
        if mtype == "playback.state":
            if self._on_playback is not None and isinstance(data.get("on"), bool):
                self._on_playback(data["on"])
            return True
        if mtype == "program.state":
            running = data.get("running")
            if not isinstance(running, bool):
                return False
            self.plays_here = data.get("here") is True
            if self.last_flags is not None:
                self.last_flags = (self.last_flags[0], running)
            if self._done_flags is not None:
                self._done_flags = (self._done_flags[0], running)
            return True
        if mtype == "speaker.state":
            acct = data.get("account")
            state = data.get("state")
            reason = data.get("reason")
            if not isinstance(acct, str) or state not in ("identified", "unknown") or not isinstance(reason, str):
                return False
            if acct == self._account:
                if state == "unknown":
                    self._demoted = True
                    self._identified = False
                    log.info("core speaker.state acct=%s state=unknown reason=%s", account_tag(self._account), reason)
                else:
                    self._demoted = False
                    self._identified = True
                self._state_q.put_nowait(data)
            return True
        if mtype == "speaker.removed":
            acct = data.get("account")
            removed = data.get("removed")
            reason = data.get("reason")
            if not isinstance(acct, str) or not isinstance(removed, bool) or not isinstance(reason, str):
                return False
            self._forget_q.put_nowait(data)
            return True
        if mtype == "reply.text":
            if not isinstance(data.get("turn_id"), str) or not isinstance(data.get("delta"), str):
                return False
            if self._turn_q is not None and data["turn_id"] == self._active_turn_id:
                self._turn_q.put_nowait(data)
            return True
        if mtype == "reply.done":
            if not isinstance(data.get("turn_id"), str) or not isinstance(data.get("reason"), str):
                return False
            if self._turn_q is not None and data["turn_id"] == self._active_turn_id:
                if data.get("verbatim") is True:
                    self._done_verbatim = True
                if isinstance(data.get("routed"), bool):
                    self._done_routed = data["routed"]
                if data.get("ignored") is True:
                    self._done_ignored = True
                if "game_active" in data or "program_running" in data:
                    self._done_flags = (data.get("game_active") is True, data.get("program_running") is True)
                else:  # older core without flags: arm the countdown, but do not treat "stop" as core-bound after it
                    self._done_flags = None
                self._turn_q.put_nowait(data)
            return True
        if mtype == "notify":
            return self._dispatch_notify(data)
        if mtype == "listening.mode":
            turn_id, mode = data.get("turn_id"), data.get("mode")
            if not isinstance(turn_id, str) or mode not in m.LISTENING_MODES:
                return False
            if turn_id == self._active_turn_id:
                self._listening_frame = (turn_id, mode)
            return True
        if mtype == "turn.acting":
            if not isinstance(data.get("turn_id"), str):
                return False
            self.acting = self.acting or data["turn_id"] == self._active_turn_id
            return True
        if mtype == "stream.play":
            return self._dispatch_stream_play(data)
        if mtype == "stream.control":
            return self._dispatch_stream_control(data)
        if mtype == "error":
            if not isinstance(data.get("code"), str):
                return False
            if data.get("fatal"):
                self._state_q.put_nowait(data)
                if self._turn_q is not None:
                    self._turn_q.put_nowait(data)
            elif self._turn_q is not None and data.get("turn_id") in (self._active_turn_id, None):
                self._turn_q.put_nowait(data)
            return True
        # Other server messages (mode, transcript.final, future types) are ignored.
        return True

    def _dispatch_stream_play(self, data: dict[str, Any]) -> bool:
        try:
            msg = m.parse_server(json.dumps(data))
        except m.ProtocolError:
            return False
        if not isinstance(msg, m.StreamPlay):
            return False
        full_url = stream_http_url(self._cfg.url, msg.url, base_url=self._cfg.stream_url)
        self.stream_id, self.stream_loop = msg.stream_id, asyncio.get_running_loop()
        if self._stream_url_play is not None:
            if is_loopback_url(full_url):
                log.warning("refusing stream url pointing at loopback id=%s", msg.stream_id)
                self.report_stream_state(
                    msg.stream_id, "error", msg.seek_s, msg.volume,
                    "core address is loopback; set [core] stream_url to an address this device can reach",
                )
                return True
            try:
                self._stream_url_play(msg.stream_id, full_url, msg.kind, msg.title, msg.seek_s, msg.volume)
                self._url_played_s, self._url_since = msg.seek_s or 0.0, None  # it plays once the device says so
            except Exception as exc:  # noqa: BLE001 - playback errors must not kill socket
                log.warning("stream url handler failed id=%s: %s", msg.stream_id, type(exc).__name__)
                self.report_stream_state(msg.stream_id, "error", msg.seek_s, msg.volume, type(exc).__name__)
            return True
        if self._stream_player is None:
            self.report_stream_state(msg.stream_id, "error", 0.0, None, "this device has no audio stream player")
            return True
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
        self._stream_task = asyncio.get_running_loop().create_task(
            self._fetch_and_play(msg, full_url)
        )
        return True

    def _dispatch_stream_control(self, data: dict[str, Any]) -> bool:
        try:
            msg = m.parse_server(json.dumps(data))
        except m.ProtocolError:
            return False
        if not isinstance(msg, m.StreamControl):
            return False
        if msg.action == "stop" and self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
        if self._stream_url_control is not None:
            try:
                self._stream_url_control(msg.stream_id, msg.action, msg.volume)
                if msg.action == "stop":
                    self.url_playing("stopped")
            except Exception as exc:  # noqa: BLE001
                log.warning("stream control handler failed id=%s: %s", msg.stream_id, type(exc).__name__)
            return True
        if self._stream_player is not None:
            self._stream_player.control(msg.stream_id, msg.action, volume=msg.volume)
        return True

    def url_playing(self, state: str) -> None:
        """What the device says of the address it was given: ``playing``, ``paused``, ``ended``. It does not say how far it is, so
        the place is the time it has been playing."""
        if self._stream_url_play is None or not self.stream_id:
            return
        now = asyncio.get_running_loop().time()
        was = self._url_since
        if was is not None:
            self._url_played_s += max(0.001, now - was)
        self._url_since = now if state == "playing" else None
        if state == "ended" and self._url_played_s == 0.0:
            return  # idle before it began is not its end
        self.report_stream_state(self.stream_id, state, self._url_played_s, None)
        if state in ("stopped", "ended"):
            self.stream_id = ""
        if self._url_tick is not None:
            self._url_tick.cancel()
            self._url_tick = None
        if state == "playing":
            self._url_tick = asyncio.get_running_loop().call_later(DEFAULT_REPORT_INTERVAL_S, self._url_still, self.stream_id)

    def _url_still(self, stream_id: str) -> None:
        if stream_id == self.stream_id and self._url_since is not None:
            self.url_playing("playing")

    async def _fetch_and_play(self, msg: m.StreamPlay, full_url: str) -> None:
        player = self._stream_player
        assert player is not None
        session = self._get_session()
        queue = None
        try:
            async with session.get(full_url, ssl=ssl.create_default_context(), allow_redirects=False,
                                   timeout=aiohttp.ClientTimeout(sock_connect=self._cfg.connect_timeout_s)) as resp:
                if resp.status != 200:
                    self.report_stream_state(msg.stream_id, "error", 0.0, msg.volume, f"http {resp.status}")
                    return
                if not self._cfg.url.lower().startswith("wss:"):
                    _require_local_peer(resp)
                ctype = str(resp.headers.get("Content-Type") or msg.content_type or "").split(";", 1)[0].strip() or None
                queue = player.start(msg.stream_id, content_type=ctype, seek_s=msg.seek_s or 0.0, volume=msg.volume)
                async for chunk in resp.content.iter_chunked(16384):
                    if chunk:
                        await asyncio.to_thread(queue.push, chunk)
                queue.finish()
        except asyncio.CancelledError:
            if queue is not None:
                queue.close()
            raise
        except Exception as exc:  # noqa: BLE001 - never leak URL or token in error report
            log.warning("stream fetch failed id=%s: %s", msg.stream_id, type(exc).__name__)
            if queue is not None:
                queue.close()
            self.report_stream_state(msg.stream_id, "error", 0.0, msg.volume, f"fetch failed ({type(exc).__name__})")

    def report_stream_state(
        self,
        stream_id: str,
        state: str,
        position_s: float | None = None,
        volume: int | None = None,
        detail: str | None = None,
    ) -> None:
        async def send() -> None:
            ws = self._ws
            if ws is None or ws.closed:
                return
            try:
                frame = m.StreamState(stream_id=stream_id, state=state, position_s=position_s,
                                      volume=volume, detail=(detail[:200] if detail else None))
                await asyncio.wait_for(ws.send_str(m.encode(frame)), timeout=self._cfg.connect_timeout_s)
            except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                log.warning("core stream.state failed acct=%s: %s", account_tag(self._account), type(exc).__name__)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(send())
        self._reports.add(task)
        task.add_done_callback(self._reports.discard)

    def _dispatch_notify(self, data: dict[str, Any]) -> bool:
        """A server-initiated ``notify`` (a timer is due, an announcement): hand it to the voice core to speak. A frame
        that is malformed is refused like any other; a notify with nowhere to go is logged by id only and dropped."""
        kind, nid, text = data.get("kind"), data.get("notify_id"), data.get("text")
        label, duration, household = data.get("label"), data.get("duration_s"), data.get("household")
        keep_s = data.get("expires_in_s")
        if (kind not in m.NOTIFY_KINDS or not isinstance(nid, str) or not isinstance(text, str) or not text.strip()
                or not (label is None or isinstance(label, str))
                or not (duration is None or (isinstance(duration, int) and not isinstance(duration, bool)))
                or not (keep_s is None or (isinstance(keep_s, int) and not isinstance(keep_s, bool)))
                or not (household is None or isinstance(household, bool))):
            return False
        if data.get("stays_home") is True:
            text = KeptHomeLine(text)
        if nid in self._seen_notify:
            return True
        self._seen_notify = [*self._seen_notify, nid][-32:]
        sink = self.notify_sink
        room_sink = self.household_notify_sink if household else None
        if (room_sink if household else sink) is None:
            log.warning("core notify id=%s acct=%s dropped: nothing to speak it", nid, account_tag(self._account))
            if household:
                self.report_notify(nid, "dropped")
            return True
        log.info("core notify id=%s kind=%s acct=%s", nid, kind, account_tag(self._account))
        try:
            if room_sink is not None:
                room_sink(self._account, nid, text, keep_s)
            elif sink is not None:
                sink(self._account, str(kind), text, label, duration)
        except Exception as exc:  # noqa: BLE001 - a failing announcement must not close the gateway connection
            log.warning("core notify id=%s sink failed: %s", nid, type(exc).__name__)
        return True

    async def ensure_connected(self) -> None:
        """Connect and identify now if there is no live connection (raises when that fails)."""
        async with self._turn_lock:
            if self._ws is None or self._ws.closed:
                await self._connect_and_identify()

    async def turn(self, text: str, check: TurnCheck | None, *, game_timeout: bool = False,
                   listening_mode: str | None = None, reply_max_words: int | None = None,
                   turn_source: str | None = None, spoken_question: str | None = None,
                   known_by: KnownBy | None = None, others_listening: bool = False, company: str | None = None,
                   limit: str | None = "keep", on_delta: Callable[[str], None] | None = None,
                   on_interim: Callable[[str], None] | None = None, voice_permit: VoicePermit | None = None) -> str:
        """``limit`` lowers the speaker's ceiling in the core (None: no limit); "keep" repeats the last spoken turn's."""
        async with self._turn_lock:
            if limit != "keep":  # under the lock: a queued turn must not change the one being sent
                self._limit = limit
            if self._ws is None or self._ws.closed:
                try:
                    await self._connect_and_identify(check)
                except _CoreNotIdentifiedError:
                    return SPOKEN_ERRORS["not_identified"]
                except asyncio.CancelledError:
                    await self.close()  # or the next turn would take a connection that never said who speaks
                    raise

            current_role = self._role_for() if self._role_for is not None else None
            strong_voice = (
                check is not None
                and not check.mixed
                and check.score is not None
                and check.score >= self._cfg.reidentify_min_score
            )
            role_changed = current_role != self._sent_introduced_role
            if role_changed or (self._demoted and strong_voice):
                lowering = _is_role_lowering(current_role, self._sent_introduced_role)
                if strong_voice:
                    assert check is not None and check.score is not None
                    ok = await self._identify(
                        score=check.score, method="voice", timeout_s=self._cfg.turn_timeout_s,
                        introduced_role=current_role,
                    )
                else:
                    ok = await self._identify(
                        score=None, method="account", timeout_s=self._cfg.turn_timeout_s,
                        introduced_role=current_role,
                    )
                if not ok:
                    if lowering:
                        self._sent_introduced_role = current_role
                    else:
                        return SPOKEN_ERRORS["not_identified"]

            ws = self._ws
            if ws is None or ws.closed:
                raise _CoreConnectionError("connection closed before turn.start")

            if known_by is not None and known_by.how == "session" and not self.knows_voice_sessions:
                # The core was replaced by an older one since the voice was judged. It would take this turn for certain.
                log.warning("a turn was not sent: this core does not know what a voice session is (upgrade core-py)")
                return SPOKEN_ERRORS["core_error"]

            self._turn_seq += 1
            turn_id = f"t-{self._turn_seq}"
            self._last_turn_id = turn_id
            self._listening_frame = None
            self.listening_request = None

            speaker_block = m.TurnSpeaker(account=self._account, check=m.InlineSpeakerCheck(
                score=check.score, mixed=bool(check.mixed)) if check is not None else None,
                voice=m.SpeakerVoice(how=known_by.how, why=known_by.why or None, nearest=known_by.nearest or None,
                                     saved=known_by.saved, alike=known_by.alike) if known_by is not None else None,
                others_listening=True if others_listening else None,
                company=company if others_listening else None)
            playing = bool(self._is_playing()) if self._is_playing is not None else None
            start_frame = m.TurnStart(turn_id=turn_id, input="game_timeout" if game_timeout else "text",
                                      text=None if game_timeout else text, speaker=speaker_block,
                                      listening_mode=listening_mode, reply_max_words=reply_max_words, turn_source=turn_source,
                                      spoken_question=spoken_question if turn_source == "followup" else None, privacy_hint=self._limit, playing=playing)
            self._done_verbatim = False
            self.last_verbatim = False
            self._done_flags = self.last_flags = (False, False)
            self._done_routed = None
            self.last_routed = None
            self._done_ignored = False
            self.last_ignored = False

            turn_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            self._active_turn_id = turn_id
            self._turn_q = turn_q
            parts: list[str] = []
            stays_home = False
            try:
                await asyncio.wait_for(
                    ws.send_str(m.encode(start_frame)),
                    timeout=self._cfg.turn_timeout_s,
                )
                deadline = asyncio.get_running_loop().time() + self._cfg.turn_timeout_s
                while True:
                    rem = deadline - asyncio.get_running_loop().time()
                    if rem <= 0:
                        raise TimeoutError("turn_timeout_s exceeded")
                    item = await asyncio.wait_for(turn_q.get(), timeout=rem)
                    if item is None:
                        raise _CoreConnectionError("connection closed mid-turn")
                    mtype = item["type"]
                    if mtype == "reply.text" and item.get("interim") is True:
                        # Said while a tool runs, no part of the reply. With nobody to speak it now it is dropped.
                        if on_interim is not None:
                            try:
                                on_interim(item["delta"])
                            except Exception as exc:  # noqa: BLE001 - a failing early-speech hook must not end the turn
                                log.warning("core turn=%s on_interim failed: %s", turn_id, type(exc).__name__)
                    elif mtype == "reply.text":
                        if voice_permit is not None:  # before on_delta, which may begin to speak it
                            voice_permit.note(item.get("stays_home") is True)
                        stays_home = stays_home or item.get("stays_home") is True
                        parts.append(item["delta"])
                        if on_delta is not None:
                            try:
                                on_delta(item["delta"])
                            except Exception as exc:  # noqa: BLE001 - a failing early-speech hook must not end the turn
                                log.warning("core turn=%s on_delta failed: %s", turn_id, type(exc).__name__)
                                on_delta = None
                    elif mtype == "reply.done":
                        reason = item["reason"]
                        log.info(
                            "core turn=%s acct=%s done=%s score=%s",
                            turn_id,
                            account_tag(self._account),
                            reason,
                            check.score if check is not None else None,
                        )
                        if reason == "complete":
                            self.last_verbatim = self._done_verbatim
                            self.last_flags = self._done_flags
                            self.last_routed = self._done_routed
                            self.last_ignored = self._done_ignored
                            if self._listening_frame is not None and self._listening_frame[0] == turn_id:
                                self.listening_request = self._listening_frame[1]
                            # A completed game turn can deliberately contain no reply.text:
                            # the umpire stays silent after a valid question.
                            out = "".join(parts).strip()
                            return KeptHomeLine(out) if stays_home else out
                        return SPOKEN_ERRORS["core_error"]
                    elif mtype == "error":
                        if item.get("fatal"):
                            await self.close()
                            raise _CoreConnectionError(f"fatal error mid-turn: {item.get('code')}")
                        log.warning(
                            "core turn=%s acct=%s error=%s",
                            turn_id,
                            account_tag(self._account),
                            item.get("code"),
                        )
                        if item.get("code") != "internal":
                            return SPOKEN_ERRORS["core_error"]
            except TimeoutError:
                log.warning("core turn=%s acct=%s timed out after %gs", turn_id, account_tag(self._account), self._cfg.turn_timeout_s)
                await self._cancel_turn(ws, turn_id, turn_q)
                return SPOKEN_ERRORS["core_error"]
            except asyncio.CancelledError:
                # The person went on speaking. The core must drop it too, or it answers the next turn with "busy".
                await self._cancel_turn(ws, turn_id, turn_q)
                raise
            finally:
                self.acting = False
                self._active_turn_id = None
                self._turn_q = None

    async def _cancel_turn(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        turn_id: str,
        turn_q: asyncio.Queue[dict[str, Any] | None],
    ) -> None:
        if ws.closed:
            return
        try:
            cancel_frame = m.TurnCancel(turn_id=turn_id)
            await asyncio.wait_for(ws.send_str(m.encode(cancel_frame)), timeout=1.0)
            # Drain until reply.done{cancelled} arrives so the socket stays clean for the next turn.
            deadline = asyncio.get_running_loop().time() + 1.0
            while True:
                rem = deadline - asyncio.get_running_loop().time()
                if rem <= 0:
                    await self.close()
                    return
                item = await asyncio.wait_for(turn_q.get(), timeout=rem)
                if item is None or item.get("type") == "reply.done":
                    return
        except (aiohttp.ClientError, OSError, TimeoutError):
            await self.close()

    async def send_listen_start(self, source: str = "wake") -> None:
        async with self._listen_lock:
            ws = self._ws
            if ws is None or ws.closed:
                return
            try:
                await asyncio.wait_for(ws.send_str(m.encode(m.ListenStart(source=source))), timeout=self._cfg.connect_timeout_s)
            except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                log.warning("core listen.start failed acct=%s: %s", account_tag(self._account), type(exc).__name__)

    def report_notify(self, notify_id: str, state: str) -> None:
        """Tell the core what became of a household announcement. When that cannot be sent, the core goes by the time that has passed."""
        async def send() -> None:
            ws = self._ws
            if ws is None or ws.closed:
                return
            try:
                await asyncio.wait_for(ws.send_str(m.encode(m.NotifyState(notify_id, state))), timeout=self._cfg.connect_timeout_s)
            except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                log.warning("core notify.state failed acct=%s: %s", account_tag(self._account), type(exc).__name__)

        task = asyncio.get_running_loop().create_task(send())
        self._reports.add(task)
        task.add_done_callback(self._reports.discard)

    async def send_listen_end(self) -> None:
        async with self._listen_lock:
            ws = self._ws
            if ws is None or ws.closed:
                return
            try:
                await asyncio.wait_for(ws.send_str(m.encode(m.ListenEnd())), timeout=self._cfg.connect_timeout_s)
            except (aiohttp.ClientError, OSError, TimeoutError) as exc:
                log.warning("core listen.end failed acct=%s: %s", account_tag(self._account), type(exc).__name__)

    async def send_check(self, turn_id: str, check: TurnCheck) -> None:
        ws = self._ws
        if ws is None or ws.closed:
            return
        frame = m.SpeakerCheck(turn_id=turn_id, account=self._account,
                               score=check.score, mixed=bool(check.mixed))
        try:
            await asyncio.wait_for(ws.send_str(m.encode(frame)), timeout=self._cfg.connect_timeout_s)
            log.info(
                "core speaker.check turn=%s acct=%s score=%s mixed=%s",
                turn_id,
                account_tag(self._account),
                check.score,
                bool(check.mixed),
            )
        except (aiohttp.ClientError, OSError, TimeoutError) as exc:
            log.warning("core speaker.check failed turn=%s acct=%s: %s", turn_id, account_tag(self._account), type(exc).__name__)

    async def forget_voice_account(self, account: str, *, timeout_s: float) -> tuple[bool, str]:
        ws = self._ws
        if ws is None or ws.closed:
            return False, "core_down"
        while True:
            try:
                self._forget_q.get_nowait()
            except asyncio.QueueEmpty:
                break
        frame = m.SpeakerRemove(account=account)
        await asyncio.wait_for(ws.send_str(m.encode(frame)), timeout=timeout_s)
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            rem = deadline - asyncio.get_running_loop().time()
            if rem <= 0:
                return False, "core_down"
            item = await asyncio.wait_for(self._forget_q.get(), timeout=rem)
            if item is None:
                return False, "core_down"
            if item.get("account") == account:
                return bool(item.get("removed")), str(item.get("reason") or "refused")


class CoreBrain:
    """``Brain`` implementation backed by ``core-py`` over gateway WebSockets (one connection per ``(room, account)``)."""

    accepts_check = True
    accepts_voice_context = True  # reply() takes ``listening_mode`` and ``reply_max_words``
    accepts_others_listening = True  # reply() takes ``others_listening``: somebody else in the call hears the reply, too
    accepts_company = True  # reply() takes ``company``: which listeners those are
    accepts_known_by = True  # reply() takes ``known_by``: how a shared microphone knows whose turn this is
    accepts_turn_source = True  # reply() takes ``turn_source``: "wake" or "followup"
    accepts_spoken_question = True  # reply() takes ``spoken_question``: last question spoken to the end on a follow-up
    accepts_stream = True  # reply() takes ``on_delta``: called with each piece of the reply as the core streams it
    accepts_interim = True  # reply() takes ``on_interim``: called with a line to say while a tool runs, not in the reply
    accepts_voice_permit = True  # reply() takes ``voice_permit``: told which pieces stay home

    def __init__(
        self,
        core_cfg: CoreConfig,
        token: str,
        room: str = "",
        *,
        session: aiohttp.ClientSession | None = None,
        records_all: bool = False,
        smoke: bool = False,
        in_house: bool = False,
        watch: tuple[str, ...] = (),
        on_playback: Callable[[bool], None] | None = None,
        is_playing: Callable[[], bool] | None = None,
        stream_sink: SampleSink | None = None,
        stream_url_play: StreamUrlPlayHandler | None = None,
        stream_url_control: StreamUrlControlHandler | None = None,
        version: BuildVersion | None = None,
        stt_host: str | None = None,
        on_stt_hints: Callable[[tuple[str, ...], tuple[str, ...]], Any] | None = None,
        satellite_kind: str | None = None,
        role_for: Callable[[], str | None] | None = None,
    ) -> None:
        """``watch``: media players this device can hear; ``on_playback`` is told whether any of them plays.
        ``records_all``: this device saves the sound of everyone who speaks here. If not, it says so while the core debugs.
        ``in_house``: this device speaks in ``room``, a room of the house, so what is announced there may be said here.
        ``smoke``: connect as a smoke check (``hello.smoke = true``) so the core never delivers household timers or notices here."""
        self._cfg = core_cfg
        self._version = version if version is not None else read_version()
        self._stt_host = stt_host.strip() if isinstance(stt_host, str) and stt_host.strip() else None
        self._on_stt_hints = on_stt_hints
        self.speaks_hosted = False
        self.english_replies = True  # the core's answer language, from hello.ok
        self.stt_names: tuple[str, ...] = ()
        self.stt_terms: tuple[str, ...] = ()
        self._satellite_kind = satellite_kind
        self.core_version: BuildVersion | None = None
        self._records_all = records_all
        self._smoke, self._in_house = smoke, in_house
        self._watch, self._on_playback, self._is_playing = watch, on_playback, is_playing
        self._token = token
        self._room = room
        self._session = session
        self._owns_session = session is None
        self._clients: dict[str, _CoreClient] = {}
        self._last_turns: dict[str, tuple[str, str]] = {}
        self._off_record_device: bool | None = None  # by what the core said when a connection was last made; None: never yet
        self.knows_voice_sessions = False  # by what the core said when a connection was last made
        self.knows_smoke_check = False  # by what the core said when a connection was last made
        self.announce_ha_only = False  # by what the core said when a connection was last made
        self.voice_newcomers_can_manage = False  # by what the core said when a connection was last made
        # by what the core said when a connection was last made; until one was, nobody introduced by voice counts as more than a child
        self.voice_newcomer_most: str | None = "child"
        self._limit_heard = False
        self.router_features: tuple[str, ...] = ()
        self.web_voice: str | None = None  # on smoke checks: on, text_only, off or down; None when the core does not say
        self.last_protocol_error: str | None = None
        self._notify_sink: NotifySink | None = None
        self._household_notify_sink: HouseholdNotifySink | None = None
        self._introduced_role_source: Callable[[str], str | None] | None = None
        self._listen_tasks: set[asyncio.Task[None]] = set()
        stream_disabled = "stream" in self._cfg.disable_capabilities
        if stream_disabled and (stream_sink is not None or stream_url_play is not None):
            log.warning("stream playback disabled by device setting ([core] disable_capabilities)")
        self._stream_url_play = None if stream_disabled else stream_url_play
        self._stream_url_control = None if stream_disabled else stream_url_control
        self._stream_player: StreamPlayer | None = (
            StreamPlayer(stream_sink, on_state=self._on_stream_state)
            if stream_sink is not None and not stream_disabled
            else None
        )
        self._stream_state_binder: Callable[[Callable[[str], None] | None], None] | None = None
        self._hello_caps: dict[str, list[str]] = _stream_hello_caps(
            self._stream_player, self._stream_url_play, self._cfg.disable_capabilities
        )

    def _on_stream_state(
        self,
        stream_id: str,
        state: str,
        position_s: float | None,
        volume: int | None,
        detail: str | None,
    ) -> None:
        loop = next((c.stream_loop for c in self._clients.values() if c.stream_id == stream_id), None)
        if loop is None or loop.is_closed():
            return

        def dispatch() -> None:
            for client in self._clients.values():  # to the connection it came on: the core takes it from no other
                if stream_id == client.stream_id:
                    client.report_stream_state(stream_id, state, position_s, volume, detail)
                    return

        try:
            loop.call_soon_threadsafe(dispatch)
        except RuntimeError:
            return

    def set_stream_duck(self, active: bool) -> None:
        """Duck or restore background stream playback while someone speaks or a reply plays."""
        if self._stream_player is not None:
            self._stream_player.set_duck(active)

    def stream_url_state(self, state: str) -> None:
        """The device that was given a stream's address (``set_stream_url_handlers``) says ``playing``, ``paused`` or ``ended``."""
        for client in self._clients.values():
            client.url_playing(state)

    # Whether the core marks what is to stay home. Until its hello.ok says so, a hosted voice says nothing that one at
    # home can say.
    core_marks_pieces = False

    def declare_hosted_voice(self) -> None:
        """Said to the core on each connection made from now on: without it nothing is marked as staying home."""
        self.speaks_hosted = True
        for client in self._clients.values():
            client.speaks_hosted = True

    def _sync_hello_caps(self) -> None:
        self._hello_caps = _stream_hello_caps(
            self._stream_player, self._stream_url_play, self._cfg.disable_capabilities
        )
        for client in self._clients.values():
            client._hello_caps = {k: list(v) for k, v in self._hello_caps.items()}

    def wire_transport(self, transport: Transport) -> None:
        """Turn ``transport.capabilities()`` (minus ``[core] disable_capabilities``) into ``Hello.capabilities`` and wiring."""
        if self._stream_state_binder is not None:
            self._stream_state_binder(None)
            self._stream_state_binder = None
        caps = transport.capabilities()
        self._hello_caps = apply_capabilities(self, caps, disabled=self._cfg.disable_capabilities)
        stream_disabled = "stream" in self._cfg.disable_capabilities
        self._stream_state_binder = (
            caps.stream.bind_state
            if isinstance(caps.stream, StreamUrlAdapter) and not stream_disabled
            else None
        )
        for client in self._clients.values():
            client._hello_caps = {k: list(v) for k, v in self._hello_caps.items()}

    def unwire_transport(self) -> None:
        """Clear capability handlers and state callbacks when ``VoiceCore.run`` exits."""
        if self._stream_state_binder is not None:
            self._stream_state_binder(None)
            self._stream_state_binder = None
        self._hello_caps = apply_capabilities(self, TransportCapabilities())
        for client in self._clients.values():
            client._hello_caps = {}

    def set_stream_sink(self, sink: SampleSink | None) -> None:
        if sink is not None and "stream" in self._cfg.disable_capabilities:
            log.warning("stream playback disabled by device setting ([core] disable_capabilities)")
            sink = None
        if self._stream_player is not None:
            self._stream_player.close()
        self._stream_player = StreamPlayer(sink, on_state=self._on_stream_state) if sink is not None else None
        for client in self._clients.values():
            client._stream_player = self._stream_player
        self._sync_hello_caps()

    def set_stream_url_handlers(
        self,
        play: StreamUrlPlayHandler | None,
        control: StreamUrlControlHandler | None = None,
    ) -> None:
        if play is not None and "stream" in self._cfg.disable_capabilities:
            log.warning("stream playback disabled by device setting ([core] disable_capabilities)")
            play = None
            control = None
        self._stream_url_play = play
        self._stream_url_control = control
        for client in self._clients.values():
            client._stream_url_play = play
            client._stream_url_control = control
        self._sync_hello_caps()

    @property
    def sound_not_saved(self) -> bool:
        """The core saves what is said for debugging, but this device does not save how it sounded."""
        return not self._records_all and any(c.core_saves_requests for c in self._clients.values())

    def __repr__(self) -> str:
        room_tag = account_tag(self._room) if self._room else "-"
        return f"CoreBrain(url={self._cfg.url!r}, device_id={self._cfg.device_id!r}, room_tag={room_tag!r})"

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            trace = aiohttp.TraceConfig()

            async def refuse_redirect(_session: Any, _context: Any, _params: Any) -> None:
                raise _CoreConnectionError("core WebSocket redirect refused")

            trace.on_request_redirect.append(refuse_redirect)
            self._session = aiohttp.ClientSession(trace_configs=[trace], trust_env=False)
            self._owns_session = True
        if self._session.trust_env or getattr(self._session, "_default_proxy", None) is not None:
            raise _CoreConnectionError("core WebSocket sessions cannot use a proxy")
        return self._session

    def _client_for(self, account_key: str) -> _CoreClient:
        client = self._clients.get(account_key)
        if client is None:
            client = _CoreClient(
                self._cfg,
                self._token,
                self._room,
                account_key,
                self._get_session,
                self._records_all,
                smoke=self._smoke,
                in_house=self._in_house,
                watch=self._watch,
                on_playback=self._on_playback,
                is_playing=self._is_playing,
                stream_player=self._stream_player,
                stream_url_play=self._stream_url_play,
                stream_url_control=self._stream_url_control,
                hello_caps=self._hello_caps,
                version=self._version,
                stt_host=self._stt_host,
                on_stt_hints=self._on_stt_hints,
                satellite_kind=self._satellite_kind,
                role_for=lambda acct=account_key: (
                    self._introduced_role_source(acct) if self._introduced_role_source is not None else None
                ),
            )
            client.speaks_hosted = self.speaks_hosted
            client.on_marks = lambda marks: setattr(self, "core_marks_pieces", marks)
            self._clients[account_key] = client

            def connected(client: _CoreClient = client) -> None:
                self.knows_voice_sessions = client.knows_voice_sessions
                self._off_record_device = client.keeps_no_sound
                self.knows_smoke_check = client.knows_smoke_check
                self.announce_ha_only = client.announce_ha_only
                self.voice_newcomers_can_manage = client.voice_newcomers_can_manage
                self.voice_newcomer_most = client.voice_newcomer_most
                self._limit_heard = True
                self.router_features = client.router_features
                self.web_voice = client.web_voice
                self.core_version = client.core_version
                self.english_replies = client.english_replies
                self.stt_names = client.stt_names
                self.stt_terms = client.stt_terms

            client.on_connected = connected
        client.notify_sink = self._notify_sink
        client.household_notify_sink = self._household_notify_sink
        return client

    @property
    def keeps_no_sound(self) -> bool:
        """Whether none of this device's sound may be recorded: it is set off the record, or the core has not yet said."""
        return self._off_record_device is not False

    async def learn_device_mode(self) -> None:
        """Ask the core how this device is set, before anybody speaks, and again until it answers. The look is a smoke check, so
        that no timer or announcement is delivered to it."""
        wait = 1.0
        while self._off_record_device is None:
            probe = _CoreClient(self._cfg, self._token, self._room, "", self._get_session, self._records_all, smoke=True,
                                version=self._version, satellite_kind=self._satellite_kind)
            try:
                await probe.read_mode()
            except Exception as e:  # noqa: BLE001 - the core is away: nothing is recorded until it has answered
                log.warning("how this device is set is not known, so no sound is recorded yet: %s", type(e).__name__)
                await asyncio.sleep(wait)
                wait = min(wait * 2, 30.0)
            else:
                self._off_record_device = probe.keeps_no_sound

    def set_introduced_role_source(self, source: Callable[[str], str | None] | None) -> None:
        """Where to look up the saved role of a voice-introduced account for ``speaker.identify``."""
        self._introduced_role_source = source

    def set_notify_sink(self, sink: NotifySink | None) -> None:
        """Where the core's server-initiated ``notify`` frames (a timer is due) go: the voice core, which speaks them."""
        self._notify_sink = sink
        for client in self._clients.values():
            client.notify_sink = sink

    def notify_state(self, account: str, notify_id: str, state: str) -> None:
        """What became of a household announcement that came for ``account``: ``playing`` or ``dropped``."""
        client = self._clients.get(account.strip().lower())
        if client is not None:
            client.report_notify(notify_id, state)

    def set_household_notify_sink(self, sink: HouseholdNotifySink | None) -> None:
        """Where room-wide household announcements (``household: true``) go."""
        self._household_notify_sink = sink
        for client in self._clients.values():
            client.household_notify_sink = sink

    def last_routed(self, identity: str) -> bool | None:
        """For smoke checks: whether the decision router handled the account's last completed turn."""
        client = self._clients.get(identity.strip().lower())
        return None if client is None else client.last_routed

    def take_verbatim(self, identity: str) -> bool:
        """True once if the account's last reply is a game ruling or score that must be spoken whole."""
        client = self._clients.get(identity.strip().lower())
        if client is None:
            return False
        flag, client.last_verbatim = client.last_verbatim, False
        return flag

    def take_ignored(self, identity: str) -> bool:
        """True once if the account's last turn was judged not addressed to the assistant."""
        client = self._clients.get(identity.strip().lower())
        if client is None:
            return False
        flag, client.last_ignored = client.last_ignored, False
        return flag

    def turn_flags(self, identity: str) -> tuple[bool, bool] | None:
        client = self._clients.get(identity.strip().lower())
        return client.last_flags if client is not None else (False, False)

    def plays_here(self) -> bool:
        """The core plays something in this room: a bare "stop" is about that, whoever says it."""
        return any(c.plays_here for c in self._clients.values())

    def action_in_progress(self, identity: str) -> bool:
        """The turn of ``identity`` that is being answered has begun to change something in the house: it is not to be cut."""
        client = self._clients.get(identity.strip().lower())
        return client is not None and client.acting

    def last_turn_ref(self, identity: str) -> tuple[str, str] | None:
        return self._last_turns.get(identity.strip().lower())

    async def reply(
        self,
        text: str,
        history: list[dict[str, str]],
        access: TurnAccess,
        *,
        check: TurnCheck | None = None,
        listening_mode: str | None = None,
        reply_max_words: int | None = None,
        turn_source: str | None = None, spoken_question: str | None = None,
        known_by: KnownBy | None = None,
        others_listening: bool = False,
        company: str | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_interim: Callable[[str], None] | None = None,
        voice_permit: VoicePermit | None = None,
    ) -> str:
        """``listening_mode`` and ``reply_max_words`` are what the voice call is doing now and how long a reply may run:
        they go to the core as they are, so it can state the mode truthfully and keep the answer short."""
        del history  # core-py owns conversation history
        account_key = (access.person or "").strip().lower()
        if not account_key:
            log.warning("core turn rejected: missing authenticated account")
            return SPOKEN_ERRORS["not_identified"]

        client = self._client_for(account_key)
        client.listening_request = None  # never carry a request over from an earlier turn
        client._listening_frame = None
        try:
            out = await client.turn(text, check, listening_mode=listening_mode, reply_max_words=reply_max_words,
                                    turn_source=turn_source, spoken_question=spoken_question, known_by=known_by,
                                    others_listening=others_listening, company=company, limit=_limit_for(access),
                                    on_delta=on_delta, on_interim=on_interim, voice_permit=voice_permit)
        except CoreProtocolError as exc:
            self.last_protocol_error = str(exc)
            log.error("core protocol error at %s: %s", self._cfg.url, exc)
            return SPOKEN_ERRORS["core_old"]
        except _CoreNotIdentifiedError:
            return SPOKEN_ERRORS["not_identified"]
        except _CoreRefusedError as exc:
            log.warning("core refused acct=%s: %s", account_tag(account_key), exc)
            await client.close()
            return str(exc)
        except (_CoreConnectionError, aiohttp.ClientError, OSError, TimeoutError) as exc:
            log.warning("core unreachable acct=%s: %s", account_tag(account_key), type(exc).__name__)
            await client.close()
            return SPOKEN_ERRORS["core_down"]

        if client.last_turn_id is not None:
            self._last_turns[account_key] = (account_key, client.last_turn_id)
        return out

    async def ensure_connected(self, identity: str) -> str | None:
        """Open ``identity``'s connection before anyone speaks, so the core can announce a due timer to a device that has been
        quiet, and reopen it after a loss. None when it is up, else why not: ``not_identified``, ``core_old`` or ``core_down``."""
        client = self._client_for(identity.strip().lower())
        self.last_protocol_error = None
        try:
            await client.ensure_connected()
        except _CoreNotIdentifiedError:
            return "not_identified"
        except CoreProtocolError as exc:
            self.last_protocol_error = str(exc)
            return "core_old"
        except _CoreRefusedError as exc:
            reason = str(exc)
            log.warning("core refused acct=%s: %s", account_tag(identity.strip().lower()), reason)
            await client.close()
            return f"core refused: {reason}"
        except (_CoreConnectionError, aiohttp.ClientError, OSError, TimeoutError) as exc:
            log.info("core not reachable acct=%s: %s", account_tag(identity.strip().lower()), type(exc).__name__)
            await client.close()
            return "core_down"
        return None

    async def learn_newcomer_limit(self, identity: str) -> None:
        """Connect as ``identity`` unless the core has said already what newcomers count as, for a transport that does not
        connect at startup. When it cannot be reached they stay children, and the next turn asks again."""
        if not self._limit_heard:
            await self.ensure_connected(identity)

    async def check_voice_name(self, name: str) -> str | None:
        """Ask the core whether a fresh voice-introduced account for ``name`` would be accepted."""
        candidate = voice_account(name.strip().lower())
        existed = candidate in self._clients
        try:
            err = await self.ensure_connected(candidate)
        finally:
            if not existed:
                client = self._clients.pop(candidate, None)
                if client is not None:
                    await client.close()
        return err

    async def forget_voice_account(self, account: str, *, by: str | None = None) -> tuple[bool, str]:
        """Ask the core to forget memories for a voice-introduced ``account``."""
        acct = account.strip().lower()
        if not by or not by.strip():
            return False, "refused"
        sender_key = by.strip().lower()
        sender: _CoreClient | None = self._clients.get(sender_key)
        close_after = False
        if sender is None or sender._ws is None or sender._ws.closed:
            existed = sender is not None
            err = await self.ensure_connected(sender_key)
            if err is not None:
                return False, "refused" if err == "not_identified" else "core_down"
            sender = self._clients.get(sender_key)
            close_after = not existed
        if sender is None:
            return False, "core_down"
        result: tuple[bool, str] = (False, "core_down")
        try:
            result = await sender.forget_voice_account(acct, timeout_s=self._cfg.connect_timeout_s)
        except (TimeoutError, OSError, aiohttp.ClientError, _CoreConnectionError):
            result = (False, "core_down")
        finally:
            if result[0]:
                old = self._clients.pop(acct, None)
                if old is not None:
                    await old.close()
            if close_after:
                self._clients.pop(sender_key, None)
                await sender.close()
        return result

    def take_listening_mode(self, identity: str) -> str | None:
        """The listening mode the core asked for on this account's last completed turn, once (None if none)."""
        client = self._clients.get(identity.strip().lower())
        if client is None:
            return None
        mode, client.listening_request = client.listening_request, None
        if client._demoted or not client._identified:
            return None  # the account lost its identification since: whatever the core said, do not act on it
        return mode

    async def game_timeout(self, identity: str) -> str:
        """Report a completed silence interval on an existing gateway connection."""
        account_key = identity.strip().lower()
        client = self._clients.get(account_key)
        if client is None:
            return ""
        try:
            result = await client.turn("", None, game_timeout=True)
            return "" if result in SPOKEN_ERRORS.values() else result
        except (CoreProtocolError, _CoreNotIdentifiedError, _CoreConnectionError,
                aiohttp.ClientError, OSError, TimeoutError) as exc:
            log.warning("game timeout unavailable acct=%s: %s", account_tag(account_key), type(exc).__name__)
            await client.close()
            return ""

    def _spawn_listen(self, coro: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        task = loop.create_task(coro)
        self._listen_tasks.add(task)
        task.add_done_callback(self._listen_tasks.discard)

    def listen_start(self, identity: str, source: str = "wake") -> None:
        """Tell the core that this satellite started listening (fire-and-forget; never delays the wake)."""
        self.set_stream_duck(True)
        if source in ("speaking", "speech", "followup"):
            targets = [c for c in self._clients.values() if c._listening]
            if targets:
                for client in targets:
                    self._spawn_listen(client.send_listen_start(source))
                return
            if source == "speaking":
                return
        key = identity.strip().lower()
        client = self._clients.get(key)
        if client is None or client._ws is None or client._ws.closed:
            client = next((c for c in self._clients.values() if c._ws is not None and not c._ws.closed), None)
        if client is None:
            return
        client._listening = True
        self._spawn_listen(client.send_listen_start(source))

    def listen_end(self, identity: str | None = None) -> None:
        """Tell the core that listening ended on every client that started it."""
        self.set_stream_duck(False)
        targets = [c for c in self._clients.values() if c._listening]
        if not targets and identity is not None:
            c = self._clients.get(identity.strip().lower())
            if c is not None:
                targets = [c]
        for client in targets:
            client._listening = False
            self._spawn_listen(client.send_listen_end())

    async def late_check(self, turn_ref: tuple[str, str], check: TurnCheck) -> None:
        account_key, turn_id = turn_ref
        client = self._clients.get(account_key)
        if client is not None:
            await client.send_check(turn_id, check)

    async def speaker_left(self, identity: str) -> None:
        key = identity.strip().lower()
        self._last_turns.pop(key, None)
        client = self._clients.pop(key, None)
        if client is not None:
            await client.close()

    async def close(self) -> None:
        if self._stream_player is not None:
            self._stream_player.close()
        for task in list(self._listen_tasks):
            task.cancel()
        if self._listen_tasks:
            await asyncio.gather(*list(self._listen_tasks), return_exceptions=True)
            self._listen_tasks.clear()
        clients = list(self._clients.values())
        self._clients.clear()
        self._last_turns.clear()
        for client in clients:
            await client.close()
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
