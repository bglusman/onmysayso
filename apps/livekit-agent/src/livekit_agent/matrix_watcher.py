"""Notice a call starting in an allowlisted room, join it, and leave when nobody else is in it.

Detection reads the legacy ``org.matrix.msc3401.call.member`` state events (what Element Call writes in its legacy and
compatibility modes, the default). A call announced only by sticky ``m.rtc.member`` events is not seen: sticky events are
not room state. Every sync wake-up for a room re-reads its state, so a missed or reordered event cannot desync us.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from librarian_voice.transport import VoiceCore

from livekit_agent import matrix_rtc as rtc_rules
from livekit_agent.config import Config
from livekit_agent.matrix_call import CallSession, KeyProvider, MatrixIdentities
from livekit_agent.matrix_client import MatrixClient, MatrixError
from livekit_agent.matrix_config import MatrixConfig, doctor_findings

log = logging.getLogger("livekit_agent.matrix")
BACKOFF_S = 5.0
COOLDOWN_S = 60.0  # after a call that failed or was refused, no new join attempt for this long (doubles per failure)
MAX_BACKOFF_S = 900.0


class Watcher:
    def __init__(self, cfg: Config, mcfg: MatrixConfig, client: MatrixClient, build_core: Callable[[Config], VoiceCore],
                 keys: KeyProvider | None = None, session_factory: Callable[..., CallSession] = CallSession,
                 clock: Callable[[], float] = time.time, cooldown_s: float = COOLDOWN_S,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep) -> None:
        self._cfg, self._m, self._c, self._build_core, self._keys = cfg, mcfg, client, build_core, keys
        self._factory, self._clock = session_factory, clock
        self._cooldown_s, self._closing, self._sleep = cooldown_s, False, sleep
        self._max_backoff_s = MAX_BACKOFF_S
        self._read_fails: dict[str, int] = {}  # consecutive unreadable passes per room (the retry delay doubles with each)
        self._fails: dict[str, int] = {}  # consecutive failed attempts per room: the retry delay doubles with each
        self._retrying: set[str] = set()
        self._not_before: dict[str, float] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._calls: dict[str, tuple[CallSession, asyncio.Task[None]]] = {}
        self._since: str | None = None

    @property
    def in_calls(self) -> set[str]:
        return {r for r, (_, t) in self._calls.items() if not t.done()}

    async def run(self) -> None:
        """Until cancelled. The first pass looks at every allowlisted room (a call already running is joined)."""
        for f in doctor_findings(self._m):
            log.warning(f)
        try:
            first = True
            while True:
                try:
                    body = await self._c.sync(self._since, 0 if first else self._m.sync_timeout_ms, self._m.rooms)
                except MatrixError as e:
                    log.error("sync failed: %s", e)
                    await asyncio.sleep(BACKOFF_S)
                    continue
                self._since = body.get("next_batch") or self._since
                rooms = body.get("rooms") or {}
                for room_id in rooms.get("invite") or {}:
                    await self.accept_invite(room_id)
                if first:  # the first pass looks at every allowlisted room (a call already running is joined)
                    first = False
                    await self.evaluate_all()
                    continue
                for room_id in rooms.get("join") or {}:
                    if room_id in self._m.rooms:
                        await self.evaluate(room_id)
        finally:
            await self.shutdown()

    async def accept_invite(self, room_id: str) -> None:
        """Join a room we were invited to, but ONLY if it is on the allowlist. Anyone can invite the account anywhere."""
        if room_id not in self._m.rooms:
            log.info("ignored an invite to a room that is not in matrix.rooms")
            return
        try:
            await self._c.join_room(room_id)
        except MatrixError as e:
            log.error("could not accept the invite to %s: %s", room_id, e)
            return
        log.info("accepted the invite to allowlisted room %s", room_id)
        await self.evaluate(room_id)

    async def evaluate_all(self) -> None:
        for room_id in self._m.rooms:
            await self.evaluate(room_id)

    async def evaluate(self, room_id: str) -> None:
        """Join if someone else is in a call here and we are not; ask the call to end if they have all gone."""
        if room_id not in self._m.rooms or self._closing:  # the allowlist is checked on every path, not only at sync
            return
        try:
            members = rtc_rules.parse_members(await self._c.room_state(room_id), int(self._clock() * 1000),
                                              default_ttl_ms=self._m.membership_expires_ms)
        except Exception as e:  # noqa: BLE001 - one room's failure (unreadable, odd data) must not stop the watcher or the other rooms
            self._read_fails[room_id] = self._read_fails.get(room_id, 0) + 1
            log.error("cannot read %s: %s", room_id, e if isinstance(e, MatrixError) else type(e).__name__)
            self._schedule_retry(room_id, self._read_fails[room_id])  # no event may ever come for this room again
            return
        self._read_fails.pop(room_id, None)
        present = bool(rtc_rules.others(members, self._m.user_id, self._m.device_id))
        running = room_id in self.in_calls
        if present and not running and self._clock() < self._not_before.get(room_id, 0.0):
            log.info("not joining %s yet: the last attempt there failed or was refused", room_id)
        elif present and not running:
            ids = MatrixIdentities(self._c, room_id, self._cfg.participants, (self._m.user_id, self._m.device_id), self._m.resolve_wait_s,
                                default_ttl_ms=self._m.membership_expires_ms)
            session = self._factory(self._cfg, self._m, self._c, room_id, ids, self._build_core, self._keys)
            task = asyncio.create_task(self._guard(room_id, session))
            self._calls[room_id] = (session, task)
        elif running and not present:
            log.info("everyone has left the call in %s", room_id)
            self._calls[room_id][0].stop.set()
        elif running:  # somebody joined or left the call: who may be heard has to be recomputed
            try:
                await self._calls[room_id][0].refresh()
            except Exception as e:  # noqa: BLE001 - a failed refresh must not end the watcher; logged
                log.error("could not refresh the call in %s: %s", room_id, type(e).__name__)

    async def _guard(self, room_id: str, session: CallSession) -> None:
        failed = False
        try:
            await session.run()
        except Exception as e:  # noqa: BLE001 - a failed call must not stop the watcher; logged with the room and type only
            failed = True
            log.error("call in %s failed: %s", room_id, type(e).__name__)
        ended_by_us = session.stop.is_set() and not (failed or session.failed)
        if not ended_by_us:  # failed, refused or dropped: wait before trying this room again
            self._fails[room_id] = self._fails.get(room_id, 0) + 1
            self._not_before[room_id] = self._clock() + self._delay(self._fails[room_id])
            if not session.refused:  # a refusal cannot get better by waiting; anything else is retried
                self._schedule_retry(room_id)
        else:
            self._fails.pop(room_id, None)  # a call that started while this one was tearing down would otherwise be missed until the next event
            t = asyncio.create_task(self._reevaluate(room_id))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

    def _delay(self, fails: int) -> float:
        """The wait before the next attempt: the cooldown, doubled for each failure in a row, up to a cap."""
        return min(self._cooldown_s * 2 ** max(fails - 1, 0), self._max_backoff_s)

    def _schedule_retry(self, room_id: str, fails: int | None = None) -> None:
        if self._closing or room_id in self._retrying:
            return
        self._retrying.add(room_id)
        t = asyncio.create_task(self._retry(room_id, self._fails.get(room_id, 1) if fails is None else fails))
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _retry(self, room_id: str, fails: int) -> None:
        """No sync event is needed to try again: when the delay ends, look at the room and join if somebody is in a call."""
        try:
            await self._sleep(self._delay(fails))
        finally:
            self._retrying.discard(room_id)
        await self.evaluate(room_id)

    async def _reevaluate(self, room_id: str) -> None:
        await asyncio.sleep(0)  # let this call's task finish so it no longer counts as running
        await self.evaluate(room_id)

    async def shutdown(self) -> None:
        self._closing = True
        for session, _ in self._calls.values():
            session.stop.set()
        tasks = [t for _, t in self._calls.values()]
        if tasks:
            await asyncio.wait(tasks, timeout=15)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._calls.clear()
