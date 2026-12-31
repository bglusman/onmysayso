"""Notice a call starting in an allowlisted room, join it, and leave when nobody else is in it.

Detection reads the legacy ``org.matrix.msc3401.call.member`` state events (what Element Call writes in its legacy and
compatibility modes, the default). A call announced only by sticky ``m.rtc.member`` events is not seen: sticky events are
not room state. Every sync wake-up for a room re-reads its state, so a missed or reordered event cannot desync us.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from onmysayso_voice.transport import VoiceCore

from livekit_agent import matrix_rtc as rtc_rules
from livekit_agent.config import Config
from livekit_agent.matrix_call import CallSession, KeyProvider, MatrixIdentities
from livekit_agent.matrix_client import MatrixClient, MatrixError
from livekit_agent.matrix_text import TextChats
from livekit_agent.matrix_config import ROOM_ID, MatrixConfig, doctor_findings

log = logging.getLogger("livekit_agent.matrix")
BACKOFF_S = 5.0
COOLDOWN_S = 60.0  # after a call that failed or was refused, no new join attempt for this long (doubles per failure)
MAX_BACKOFF_S = 900.0
DM_STATE_FILE = "matrix-dm-rooms.json"
ENCRYPTED_DM_NOTICE = ("I can only take calls in chats that are not end-to-end encrypted for now, and this direct chat is encrypted, "
                       "so I cannot join a call here. Whoever runs me can open an unencrypted direct chat for you, or you can "
                       "call from a room I am set up for.")
LEGACY_CALL_NOTICE = "I can't take this kind of call yet. Please start an Element Call in this chat."


def load_dm_state(path: Path | None) -> tuple[list[str], list[str]]:
    """(direct rooms learned, encrypted direct rooms already explained) from the small state file; empty when none."""
    if path is None or not path.exists():
        return [], []
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        log.error("cannot read %s: %s", path.name, type(e).__name__)
        return [], []
    def ids(key: str) -> list[str]:
        return [r for r in raw.get(key) or [] if isinstance(r, str) and ROOM_ID.fullmatch(r)] if isinstance(raw, dict) else []
    return ids("dm_rooms"), ids("explained")


def save_dm_state(path: Path | None, dm_rooms: list[str], explained: list[str]) -> None:
    if path is None:
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"dm_rooms": dm_rooms, "explained": explained}, indent=1))
    tmp.replace(path)


class Watcher:
    def __init__(self, cfg: Config, mcfg: MatrixConfig, client: MatrixClient, build_core: Callable[..., VoiceCore],
                 keys: KeyProvider | None = None, session_factory: Callable[..., CallSession] = CallSession,
                 clock: Callable[[], float] = time.time, cooldown_s: float = COOLDOWN_S,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep, state_path: Path | None = None,
                 text: TextChats | None = None) -> None:
        self._cfg, self._m, self._c, self._build_core, self._keys = cfg, mcfg, client, build_core, keys
        self._factory, self._clock = session_factory, clock
        self._text = text
        self._cooldown_s, self._closing, self._sleep = cooldown_s, False, sleep
        self._max_backoff_s = MAX_BACKOFF_S
        self._read_fails: dict[str, int] = {}  # consecutive unreadable passes per room (the retry delay doubles with each)
        self._fails: dict[str, int] = {}  # consecutive failed attempts per room: the retry delay doubles with each
        self._retrying: set[str] = set()
        self._not_before: dict[str, float] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._calls: dict[str, tuple[CallSession, asyncio.Task[None]]] = {}
        self._since: str | None = None
        self._state_path = state_path
        self._dm_rooms: list[str] = []  # direct rooms learned from accepted invites (persisted)
        self._explained: list[str] = []  # encrypted direct rooms the refusal was already posted in (persisted)
        self._load_learned()
        self._seen_invites: set[str] = set()
        self._answered_legacy_calls: deque[tuple[str, str]] = deque(maxlen=500)

    @property
    def rooms(self) -> tuple[str, ...]:
        """The live allowlist: matrix.rooms, plus the direct rooms learned while any account is listed for them."""
        return (*self._m.rooms, *(r for r in self._dm_rooms if self._m.accept_dm_from and r not in self._m.rooms))

    def _listed(self, user_id: str) -> bool:
        return user_id.lower() in {u.lower() for u in self._m.accept_dm_from}

    def _load_learned(self) -> None:
        """Read the state file (also when another process, ``livekit-agent-matrix dm``, has added a room to it)."""
        if self._state_path is None:
            return
        dm, explained = load_dm_state(self._state_path)
        self._dm_rooms = list(dict.fromkeys([*self._dm_rooms, *dm]))
        self._explained = list(dict.fromkeys([*self._explained, *explained]))

    def _save_learned(self) -> None:
        try:
            save_dm_state(self._state_path, self._dm_rooms, self._explained)
        except OSError as e:
            log.error("cannot save the learned direct rooms: %s (they will be forgotten at restart)", type(e).__name__)

    async def _ensure_display_name(self) -> None:
        if not self._m.display_name:
            return
        try:
            if await self._c.display_name(self._m.user_id) != self._m.display_name:
                await self._c.set_display_name(self._m.user_id, self._m.display_name)
                log.info("set the display name of %s", self._m.user_id)
        except MatrixError as e:
            log.error("could not set the display name: %s", e)

    @property
    def in_calls(self) -> set[str]:
        return {r for r, (_, t) in self._calls.items() if not t.done()}

    async def run(self) -> None:
        """Until cancelled. The first pass looks at every allowlisted room (a call already running is joined)."""
        for f in doctor_findings(self._m):
            log.warning(f)
        await self._ensure_display_name()
        try:
            first = True
            while True:
                try:
                    body = await self._c.sync(self._since, 0 if first else self._m.sync_timeout_ms,
                                              None if self._m.accept_dm_from else self.rooms, messages=self._text is not None)
                except MatrixError as e:
                    log.error("sync failed: %s", e)
                    await asyncio.sleep(BACKOFF_S)
                    continue
                self._since = body.get("next_batch") or self._since
                rooms = body.get("rooms") or {}
                for room_id, invite in (rooms.get("invite") or {}).items():
                    await self.accept_invite(room_id, invite)
                if first:  # the first pass looks at every allowlisted room (a call already running is joined)
                    first = False
                    await self.evaluate_all()
                    continue
                for room_id in rooms.get("join") or {}:
                    if room_id not in self.rooms and self._m.accept_dm_from:
                        self._load_learned()  # a direct room made by `livekit-agent-matrix dm` is learned from the state file
                    if room_id in self.rooms:
                        events = ((rooms["join"][room_id] or {}).get("timeline") or {}).get("events") or []
                        if self._text is not None:  # never the first pass: what was written while we were away stays unanswered
                            self._text.heard(room_id, events, None if room_id in self._m.rooms else self._listed)
                        await self.handle_legacy_calls(room_id, events)
                        await self.evaluate(room_id)
        finally:
            await self.shutdown()

    async def accept_invite(self, room_id: str, invite: dict[str, Any] | None = None) -> None:
        """Join a room we were invited to, but ONLY if it is on the allowlist or is a direct chat from a listed account (and
        direct chats are learned automatically). Anyone can invite the account anywhere."""
        if room_id in self.rooms:
            await self._join(room_id)
            return
        sender = self._direct_inviter(invite)
        if sender is None or not self._listed(sender):
            log.info("ignored an invite to a room that is not in matrix.rooms")
            return
        if not self._m.dm_auto_allow:
            if room_id not in self._seen_invites:
                self._seen_invites.add(room_id)
                log.info("a listed account invited the agent to a direct chat %s; matrix.dm_auto_allow is false, so it was not "
                         "joined (add the room to matrix.rooms, or set dm_auto_allow)", room_id)
            return
        if not await self._join(room_id, quiet=True):
            return
        try:
            state = await self._c.room_state(room_id)
        except MatrixError as e:
            # The invite is not sent again once we have joined: learn the chat now. ``evaluate`` reads it again (and retries),
            # and a call in an encrypted one is refused as for any room.
            log.error("could not read the direct chat %s after joining: %s", room_id, e)
            state = []
        if rtc_rules.is_encrypted(state) and not await self._can_protect(room_id):
            await self._explain_encrypted(room_id)
            return
        self._dm_rooms.append(room_id)
        self._save_learned()
        log.info("accepted the direct chat %s from a listed account and added it to the live allowlist", room_id)
        await self.evaluate(room_id)

    def _direct_inviter(self, invite: dict[str, Any] | None) -> str | None:
        """Who invited us to a DIRECT chat, from the stripped invite state (None: not a direct invite)."""
        events = ((invite or {}).get("invite_state") or {}).get("events") or []
        for e in events:
            if isinstance(e, dict) and e.get("type") == "m.room.member" and e.get("state_key") == self._m.user_id and (e.get("content") or {}).get("is_direct") is True \
                    and (e.get("content") or {}).get("membership") == "invite" and isinstance(e.get("sender"), str):
                return str(e["sender"])
        return None

    async def _can_protect(self, room_id: str) -> bool:
        return self._keys is not None and await self._keys.e2ee_options(room_id) is not None

    async def _explain_encrypted(self, room_id: str) -> None:
        """Say once, in the room, why a call there is not possible; and remember that we did."""
        if room_id in self._explained:
            log.info("direct chat %s is encrypted: not joined for calls (already explained there)", room_id)
            return
        try:
            await self._c.send_notice(room_id, ENCRYPTED_DM_NOTICE)
        except MatrixError as e:
            log.error("could not explain in %s: %s", room_id, e)
            return
        self._explained.append(room_id)
        self._save_learned()
        log.warning("direct chat %s is end-to-end encrypted: refused for calls and explained in the room", room_id)

    async def _join(self, room_id: str, quiet: bool = False) -> bool:
        try:
            await self._c.join_room(room_id)
        except MatrixError as e:
            log.error("could not accept the invite to %s: %s", room_id, e)
            return False
        if not quiet:
            log.info("accepted the invite to allowlisted room %s", room_id)
            await self.evaluate(room_id)
        return True

    async def handle_legacy_calls(self, room_id: str, events: list[dict[str, Any]]) -> None:
        """Legacy Matrix VoIP (``m.call.invite``) is not supported: answer once per call for allowed accounts and rooms."""
        if room_id not in self.rooms or self._closing:
            return
        for ev in events:
            if not isinstance(ev, dict) or ev.get("type") != "m.call.invite":
                continue
            sender = ev.get("sender")
            if not isinstance(sender, str) or sender == self._m.user_id:
                continue
            if sender not in self._cfg.participants.members:
                continue
            if room_id not in self._m.rooms and not self._listed(sender):
                continue
            content = ev.get("content")
            call_id = content.get("call_id") if isinstance(content, dict) else None
            if not isinstance(call_id, str) or not call_id.strip():
                continue
            key = (room_id, call_id)
            if key in self._answered_legacy_calls:
                continue
            self._answered_legacy_calls.append(key)
            try:
                await self._c.send_notice(room_id, LEGACY_CALL_NOTICE)
            except MatrixError as e:
                log.error("could not answer legacy call invite in %s: %s", room_id, e)

    async def evaluate_all(self) -> None:
        for room_id in self.rooms:
            await self.evaluate(room_id)

    async def evaluate(self, room_id: str) -> None:
        """Join if someone else is in a call here and we are not; ask the call to end if they have all gone."""
        if room_id not in self.rooms or self._closing:  # the allowlist is checked on every path, not only at sync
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
        callers = rtc_rules.others(members, self._m.user_id, self._m.device_id)
        if room_id not in self._m.rooms:  # a direct chat: asked at every call, so an account taken off the list is out at once
            callers = [c for c in callers if self._listed(c.user_id)]
        present = bool(callers)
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
        if self._text is not None:
            await self._text.close()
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
