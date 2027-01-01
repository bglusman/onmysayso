"""One Element Call as the agent sees it: decide whether to join, get an SFU token, connect, publish and keep alive our call
membership, run the voice core on the LiveKit transport, and clear the membership when done.

Encryption is decided in ONE place, ``decide_join``: a call is joined only if its media can be protected the way the room
is. A room with end-to-end encryption needs a ``KeyProvider`` (none is shipped yet: the planned Matrix E2EE work plugs in
there, one key per participant); a room without it is joined only when ``allow_unencrypted_rooms`` is set, which is for the
first live test. Nothing here prefers the unencrypted path.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

from livekit import rtc
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.transport import Speaker, VoiceCore, ceiling_for
from onmysayso_voice.speakerid.policy import Tier

from livekit_agent import matrix_rtc as rtc_rules
from onmysayso_client.settings import on_house_network
from livekit_agent.config import Config, wake_word_status_line
from livekit_agent.lk_transport import LiveKitTransport
from livekit_agent.matrix_client import MatrixClient, MatrixError
from livekit_agent.matrix_config import MatrixConfig
from livekit_agent.room_agent import play_in_call

log = logging.getLogger("livekit_agent.matrix")
CANCEL_TRIES, CANCEL_PAUSE_S = 3, 0.05


class KeyProvider(Protocol):
    """Where Matrix end-to-end encryption of call media plugs in (not implemented yet). Per-participant keys arrive as Olm
    to-device events; an implementation turns them into LiveKit key-provider options for the room it is asked about."""

    async def e2ee_options(self, room_id: str) -> rtc.E2EEOptions | None:
        """Options for this room, or None when it cannot protect the call (the join is then refused)."""


class NoKeyProvider:
    async def e2ee_options(self, room_id: str) -> rtc.E2EEOptions | None:
        return None


@dataclass(frozen=True)
class JoinDecision:
    join: bool
    reason: str
    encryption: rtc.E2EEOptions | None = None


async def decide_join(room_id: str, encrypted: bool, allow_unencrypted: bool, keys: KeyProvider) -> JoinDecision:
    if encrypted:
        opts = await keys.e2ee_options(room_id)
        if opts is None:
            return JoinDecision(False, "room is end-to-end encrypted and no Matrix key provider is configured (not implemented yet)")
        return JoinDecision(True, "encrypted", opts)
    if not allow_unencrypted:
        return JoinDecision(False, "room is not encrypted and matrix.allow_unencrypted_rooms is false")
    return JoinDecision(True, "UNENCRYPTED room joined because matrix.allow_unencrypted_rooms is true")


class MembershipPublisher:
    """Our call membership in a room: a delayed leave scheduled first (so a crash clears us), then the join, then a loop that
    pushes the delayed leave back. ``stop`` sends the leave and cancels the delayed one. If the delayed event cannot be
    kept alive the call ends (``lost`` is set): the room must not keep showing an agent that is gone."""

    def __init__(self, client: MatrixClient, mcfg: MatrixConfig, room_id: str, transports: list[dict[str, Any]],
                 clock: Callable[[], float] = time.time) -> None:
        self._c, self._m, self._room, self._transports, self._clock = client, mcfg, room_id, transports, clock
        self._key = rtc_rules.state_key(mcfg.user_id, mcfg.device_id)
        # How long one membership write lives: the configured expiry, but a sticky event is capped by the homeserver.
        self.lifetime_ms = mcfg.membership_expires_ms if mcfg.membership == "legacy" else min(mcfg.membership_expires_ms, rtc_rules.MAX_STICKY_MS)
        self._delay_id: str | None = None
        self._task: asyncio.Task[None] | None = None
        self.lost = asyncio.Event()
        self.degraded = False  # no delayed leave: the membership is plain and short-lived

    async def start(self) -> None:
        m = self._m
        if m.membership == "legacy" and not await self._schedule_delayed_leave():
            self.degraded = True
            self.lifetime_ms = min(self.lifetime_ms, m.fallback_expires_ms)
            log.warning("WARNING the homeserver has no usable delayed events (MSC4140): joining with a plain membership that "
                        "expires after %d s and is refreshed; after a crash a stale membership stays that long", self.lifetime_ms // 1000)
        await self._join()
        self._task = asyncio.create_task(self._keepalive())
        self._task.add_done_callback(self._failed)

    async def _schedule_delayed_leave(self) -> bool:
        """Schedule the delayed leave (so a crash clears us). False when the homeserver cannot do delayed events."""
        try:
            if not await self._c.supports_delayed_events():
                return False
        except MatrixError as e:
            log.warning("cannot tell whether the homeserver has delayed events (%s)", e)
            return False
        await self._cancel_stale_delayed_leaves()
        try:
            self._delay_id = await self._c.send_delayed_state(self._room, rtc_rules.CALL_MEMBER, self._key, {}, self._m.delayed_leave_ms)
        except MatrixError as e:
            if e.errcode in ("M_UNRECOGNIZED", "M_UNKNOWN") or e.status in (200, 404, 405, 501):
                return False  # advertised but not served (200: it answered without a delay id, so nothing is scheduled)
            raise
        return True

    async def _cancel_stale_delayed_leaves(self) -> None:
        """A crashed earlier run of THIS device may have left its delayed leave pending: it would fire later over this
        session's membership. Cancel those (same room, type and state key), and only those."""
        for item in await self._c.scheduled_delayed():
            if (item.get("room_id"), item.get("type"), item.get("state_key")) == (self._room, rtc_rules.CALL_MEMBER, self._key):
                delay_id = item.get("delay_id")
                if isinstance(delay_id, str):
                    try:
                        await self._c.update_delayed(delay_id, "cancel")
                        log.info("cancelled a stale delayed leave of this device in %s", self._room)
                    except MatrixError as e:
                        log.warning("could not cancel a stale delayed leave in %s: %s", self._room, e)

    async def _join(self) -> None:
        m = self._m
        if m.membership == "legacy":
            body = rtc_rules.legacy_content(m.user_id, m.device_id, self._transports, expires_ms=self.lifetime_ms,
                                            created_ts=int(self._clock() * 1000))
            await self._c.send_state(self._room, rtc_rules.CALL_MEMBER, self._key, body)
        else:
            body = rtc_rules.sticky_content(m.user_id, m.device_id, self._transports)
            await self._c.send_sticky(self._room, rtc_rules.STICKY_MEMBER, body, self.lifetime_ms)

    async def _keepalive(self) -> None:
        m, failures = self._m, 0
        next_join = self._clock() + self.lifetime_ms / 2000
        while True:
            await asyncio.sleep(m.restart_ms / 1000)
            try:
                if self._delay_id is not None:
                    await self._c.update_delayed(self._delay_id, "restart")
                if self._clock() >= next_join:  # refresh before the membership's own expiry
                    await self._join()
                    next_join = self._clock() + self.lifetime_ms / 2000
                failures = 0
            except MatrixError as e:
                failures += 1
                log.error("call membership keep-alive failed (%d): %s", failures, e)
                if failures >= 3:
                    return

    def _failed(self, t: asyncio.Task[None]) -> None:
        if not t.cancelled():
            self.lost.set()

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        m = self._m
        try:
            if m.membership == "legacy":
                await self._clear_legacy()
            else:
                body = {"slot_id": rtc_rules.SLOT_ID, "member": {"id": rtc_rules.member_id(m.user_id, m.device_id), "membership": "leave"},
                        "msc4354_sticky_key": rtc_rules.member_id(m.user_id, m.device_id)}
                await self._c.send_sticky(self._room, rtc_rules.STICKY_MEMBER, body, self.lifetime_ms)
        except MatrixError as e:  # the delayed leave (if scheduled) still clears us; say so loudly
            log.error("could not clear call membership in %s (%s); the delayed leave will expire it", self._room, e)

    async def _clear_legacy(self) -> None:
        """Leave. With a delayed leave pending, ask the homeserver to send it now: the leave and the removal of the pending
        event are one step, so a stale delayed leave can never fire later over a newer session's membership. If that fails,
        send the leave ourselves and cancel the pending one, retrying the cancel."""
        if self._delay_id is not None:
            try:
                await self._c.update_delayed(self._delay_id, "send")
                return
            except MatrixError as e:
                log.warning("could not send the delayed leave (%s): leaving by hand", e)
        await self._c.send_state(self._room, rtc_rules.CALL_MEMBER, self._key, {})
        if self._delay_id is None:
            return
        for attempt in range(CANCEL_TRIES):
            try:
                await self._c.update_delayed(self._delay_id, "cancel")
                return
            except MatrixError as e:
                if attempt == CANCEL_TRIES - 1:
                    log.error("could not cancel the pending delayed leave (%s): it may fire later and clear a newer membership", e)
                else:
                    await asyncio.sleep(CANCEL_PAUSE_S * (attempt + 1))


class MatrixIdentities:
    """LiveKit identity -> Speaker for one room, from the room's membership events (``matrix_rtc``). The agent's own
    identities are not speakers. A participant that no membership explains is unknown (restricted); one that joined a moment
    before its membership event is given ``wait_s`` to appear."""

    def __init__(self, client: MatrixClient, room_id: str, directory: ParticipantDirectory, own: tuple[str, str],
                 wait_s: float, clock: Callable[[], float] = time.time, default_ttl_ms: int = 14_400_000) -> None:
        self._c, self._room, self._dir, self._own, self._wait, self._clock = client, room_id, directory, own, wait_s, clock
        self._ttl = default_ttl_ms
        self._index: dict[str, str] = {}

    async def refresh(self, state: list[dict[str, Any]] | None = None) -> list[rtc_rules.Member]:
        members = rtc_rules.parse_members(state if state is not None else await self._c.room_state(self._room),
                                           int(self._clock() * 1000), default_ttl_ms=self._ttl)
        self._index = rtc_rules.identity_index(members)
        return members

    def lookup(self, identity: str) -> Speaker | None:
        """Who this LiveKit identity is RIGHT NOW (from the last refresh), without waiting; None if no membership explains it."""
        user = self._index.get(identity)
        return None if user is None else Speaker(user, ceiling_for(user, self._dir))

    async def resolve(self, identity: str) -> Speaker | None:
        deadline = self._clock() + self._wait
        while True:
            if identity in rtc_rules.livekit_identities(*self._own, rtc_rules.member_id(*self._own)):
                return None  # our own voice
            if (known := self.lookup(identity)) is not None:
                return known
            if self._clock() >= deadline:
                log.warning("participant is in the call but in no membership event: treated as unknown")
                return Speaker(identity, Tier.RESTRICTED)
            await asyncio.sleep(min(1.0, self._wait))
            with contextlib.suppress(MatrixError):
                await self.refresh()


def check_sfu_url(url: str) -> None:
    """The SFU URL must be ws(s); plain ws only on the house network. The call's access token and audio go to it."""
    scheme = urlparse(url).scheme
    if scheme not in ("ws", "wss") or (scheme == "ws" and not on_house_network(url)):
        raise MatrixError(f"refusing the SFU URL: it must be wss (ws only on the house network), got a {scheme or 'no'} URL")


ConnectRoom = Callable[[str, str, rtc.E2EEOptions | None], Awaitable[Any]]


async def connect_livekit(url: str, jwt: str, encryption: rtc.E2EEOptions | None) -> Any:
    room = rtc.Room()
    await room.connect(url, jwt, rtc.RoomOptions(auto_subscribe=True, encryption=encryption))
    return room


class CallSession:
    """Join one call and stay until ``stop`` is set, the room disconnects or the membership is lost."""

    def __init__(self, cfg: Config, mcfg: MatrixConfig, client: MatrixClient, room_id: str, identities: MatrixIdentities,
                 build_core: Callable[..., VoiceCore], keys: KeyProvider | None = None,
                 connect: ConnectRoom = connect_livekit) -> None:
        self._cfg, self._m, self._c, self._room, self._ids = cfg, mcfg, client, room_id, identities
        self._build_core, self._keys, self._connect = build_core, keys or NoKeyProvider(), connect
        self.stop = asyncio.Event()
        self._transport_kwargs: dict[str, Any] = {}  # tests inject fake audio plumbing here
        self._transport: LiveKitTransport | None = None
        self._encrypted_at_join = False
        self.joined = False  # the call was actually entered
        self.refused = False  # it was declined (encryption, power level): retrying cannot help until config or room changes
        self.failed = False  # it ended because something broke (core, membership), not because it was over or refused

    async def _sfu(self, member: str) -> tuple[str, str, list[dict[str, Any]]]:
        """(SFU URL, JWT, transports to publish) for this call. The published transport is what clients will use to find the
        SFU (what the homeserver advertises, or ``matrix.sfu_url``); the SFU URL is only ever a ws(s) URL."""
        m = self._m
        if m.jwt_mode == "service":
            assert m.jwt_service_url is not None  # parse_matrix guarantees it
            url, jwt = await self._c.service_token(m.jwt_service_url, self._room, rtc_rules.SLOT_ID, m.user_id, m.device_id, member)
            url = m.sfu_url or url
            check_sfu_url(url)  # whatever its source, the call's token and audio go only to a safe URL
            return url, jwt, [{"type": "livekit", "livekit_service_url": m.jwt_service_url}]
        if m.sfu_url:  # an explicit SFU needs no discovery
            url = m.sfu_url
        else:
            offered = await self._c.rtc_transports()
            if not offered:
                raise MatrixError("the homeserver advertises no LiveKit transport and matrix.sfu_url is not set")
            url = offered[0]["livekit_service_url"]
            if not url.startswith(("ws://", "wss://")):
                raise MatrixError(f"the homeserver advertises a jwt service URL ({url.split('://')[0]}://...) instead of an SFU URL "
                                  "(the legacy layout): set matrix.jwt_mode = service, or set matrix.sfu_url")
        check_sfu_url(url)
        # A native (MSC4143/MSC4512) SFU is published as the homeserver advertises it, ``{"type": "livekit", "url": ...}``: it
        # is what Element Call writes for itself, and a ``livekit_service_url`` here makes Element treat the ws(s) URL as a
        # legacy jwt service, so it never finds the agent's media ("waiting for media").
        return url, await self._c.livekit_token(self._room, rtc_rules.SLOT_ID, url, member), [{"type": "livekit", "url": url}]

    async def refresh(self) -> None:
        """The room's membership changed: recompute who each speaker is. An account that left or was removed is dropped from
        the call's audio at once; one that is now explained (or explained differently) is reopened as that account."""
        if self._transport is None:
            return
        state = await self._c.room_state(self._room)
        if rtc_rules.is_encrypted(state) and not self._encrypted_at_join:  # the room became encrypted while we were in the call
            decision = await decide_join(self._room, True, self._m.allow_unencrypted_rooms, self._keys)
            if not decision.join:
                log.warning("leaving the call in %s: %s", self._room, decision.reason)
                self.refused = True
                self.stop.set()
                return
        await self._ids.refresh(state)
        await self._transport.reconcile(self._ids.lookup)

    async def run(self) -> None:
        m, state = self._m, await self._c.room_state(self._room)
        self._encrypted_at_join = rtc_rules.is_encrypted(state)
        decision = await decide_join(self._room, self._encrypted_at_join, m.allow_unencrypted_rooms, self._keys)
        if not decision.join:
            log.warning("not joining the call in %s: %s", self._room, decision.reason)
            self.refused = True
            return
        if decision.encryption is None:
            log.warning("joining the call in %s UNENCRYPTED (matrix.allow_unencrypted_rooms = true, first-test setting)", self._room)
        if not rtc_rules.can_send_state(state, m.user_id, rtc_rules.CALL_MEMBER):
            log.error("not joining %s: %s lacks the power level to send %s", self._room, m.user_id, rtc_rules.CALL_MEMBER)
            self.refused = True
            return
        await self._ids.refresh()
        url, jwt, transports = await self._sfu(rtc_rules.member_id(m.user_id, m.device_id))
        room = await self._connect(url, jwt, decision.encryption)
        publisher = MembershipPublisher(self._c, m, self._room, transports)
        core_task: asyncio.Task[None] | None = None
        try:
            transport = self._transport = LiveKitTransport(room, self._ids.resolve, agent_identity=self._cfg.agent_name,
                                                           playback_rate=self._cfg.tts_sample_rate, **self._transport_kwargs)
            core = self._build_core(self._cfg, room=self._room)
            play_in_call(core, transport, self._cfg.tts_sample_rate)  # before run: the core is told at connect what can be played
            core_task = asyncio.create_task(core.run(transport))
            await publisher.start()  # visible in the call only once we can hear and speak
            self.joined = True
            log.info("joined the call in %s", self._room)
            log.info("%s", wake_word_status_line(self._cfg, room=self._room))
            waits = [asyncio.create_task(w.wait()) for w in (self.stop, publisher.lost)] + [core_task]
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            for w in waits[:2]:
                w.cancel()
            if publisher.lost.is_set():
                self.failed = True
                log.error("call membership lost in %s: leaving", self._room)
            if core_task.done() and not core_task.cancelled():
                err = core_task.exception()
                if err is not None:  # Wyoming down, bad LLM settings, ...: said once, by type only (never the content)
                    self.failed = True
                    log.error("the voice core in %s stopped: %s", self._room, type(err).__name__)
        finally:
            if core_task is not None:  # stop speaking and listening first, then clear the membership, then leave
                core_task.cancel()
                await asyncio.gather(core_task, return_exceptions=True)
            await publisher.stop()
            await room.disconnect()
            log.info("left the call in %s", self._room)
