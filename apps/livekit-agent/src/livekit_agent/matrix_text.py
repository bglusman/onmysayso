"""A message typed to the bot is a turn in the core, and its answer is posted back in the same room.

Only the accounts in ``[participants]`` are answered, each with the rights they have in a call, and only in a chat with
nobody else in it: an answer can hold private things, and a room keeps it for everyone there. What is typed is never
logged.

The room's connection to the core is kept while the chat is going on, for its thread, and closed after ``IDLE_S``. A
connected device is where the core tells a due timer, so one left open would take timers from the speakers at home. A
timer that falls due while it is open is told in the chat; a later one is announced as after a call. The bot answers with ``m.notice`` (a timer is told with ``m.text``, which notifies); it does not read its own, so two bots cannot talk each other round in circles.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from onmysayso_client.core_brain import CoreBrain
from onmysayso_voice.speakerid.access import TurnAccess
from onmysayso_voice.speakerid.livekit import ParticipantDirectory, from_participant
from onmysayso_voice.transport.access import access_for

from livekit_agent.matrix_client import MatrixClient, MatrixError

log = logging.getLogger("livekit_agent.matrix")

MAX_CHARS = 2000  # what the protocol takes in one turn
IDLE_S = 180.0
MAX_AGE_S = 120.0  # an older message is history (a room just joined brings some), not something just asked
MAX_WAITING = 8  # per room
ENCRYPTED_NOTICE = "I cannot read encrypted messages yet. Write to me in a chat without encryption."
TOO_LONG_NOTICE = f"That is longer than I can take: {MAX_CHARS} characters at most."
NOT_ALONE_NOTICE = "I only answer typed messages in a chat with just the two of us, so nothing private is shown to others."
TOO_MANY_NOTICE = "I am still answering your earlier messages. Send that one again in a moment."


class TextChats:
    def __init__(self, client: MatrixClient, user_id: str, participants: ParticipantDirectory,
                 brain_for: Callable[[str], CoreBrain], clock: Callable[[], float] = time.time,
                 idle_s: float = IDLE_S) -> None:
        """``brain_for``: the core connection for one room (a new one is asked for once per room)."""
        self._c, self._me, self._participants, self._brain_for = client, user_id, participants, brain_for
        self._brains: dict[str, CoreBrain] = {}
        self._seen: deque[str] = deque(maxlen=500)
        self._last: dict[str, asyncio.Task[None]] = {}  # per room, so answers come in the order asked
        self._waiting: dict[str, int] = {}
        self._said: set[tuple[str, str]] = set()  # (room, notice) posted once
        self._tasks: set[asyncio.Task[None]] = set()
        self._clock, self._started = clock, clock()
        self._idle_s = idle_s
        self._idle: dict[str, asyncio.TimerHandle] = {}

    def _access(self, sender: str) -> TurnAccess:
        return replace(access_for(from_participant(sender, self._participants).tier, None), person=sender)

    def heard(self, room_id: str, events: list[dict[str, Any]], listed: Callable[[str], bool] | None = None) -> None:
        """The new timeline events of an allowlisted room. ``listed``: who may write here (a direct chat), else anybody known."""
        for event in events:
            sender, event_id = event.get("sender"), event.get("event_id")
            if not isinstance(sender, str) or sender == self._me or sender not in self._participants.members:
                continue
            if (listed is not None and not listed(sender)) or not isinstance(event_id, str) or event_id in self._seen:
                continue
            sent = event.get("origin_server_ts")
            if not isinstance(sent, int) or sent / 1000 < max(self._started, self._clock() - MAX_AGE_S):
                continue
            content = event.get("content")
            if not isinstance(content, dict):
                continue
            if event.get("type") == "m.room.encrypted":
                if (room_id, ENCRYPTED_NOTICE) not in self._said:
                    self._said.add((room_id, ENCRYPTED_NOTICE))
                    self._after(room_id, self._post(room_id, ENCRYPTED_NOTICE))
                continue
            body, relates = content.get("body"), content.get("m.relates_to")
            if (event.get("type") != "m.room.message" or content.get("msgtype") != "m.text" or not isinstance(body, str)
                    or not body.strip() or (isinstance(relates, dict) and relates.get("rel_type") == "m.replace")):
                continue
            self._seen.append(event_id)
            if len(body.strip()) > MAX_CHARS:
                self._after(room_id, self._post(room_id, TOO_LONG_NOTICE))
                continue
            if self._waiting.get(room_id, 0) >= MAX_WAITING:
                self._after(room_id, self._post(room_id, TOO_MANY_NOTICE))
                continue
            self._waiting[room_id] = self._waiting.get(room_id, 0) + 1
            self._after(room_id, self._answer(room_id, sender, body.strip()))

    def _after(self, room_id: str, work: Any) -> None:
        earlier = self._last.get(room_id)

        async def run() -> None:
            if earlier is not None:
                await asyncio.wait([earlier])
            await work

        task = self._last[room_id] = asyncio.create_task(run())
        self._keep(task)

    def _keep(self, task: asyncio.Task[None]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _alone_with(self, room_id: str, sender: str) -> bool:
        """Whether nobody but ``sender`` and this bot is in the room, or invited to it."""
        there = {e.get("state_key") for e in await self._c.room_state(room_id)
                 if e.get("type") == "m.room.member" and (e.get("content") or {}).get("membership") in ("join", "invite")}
        return {str(u).lower() for u in there} == {sender.lower(), self._me.lower()}

    def _brain(self, room_id: str, sender: str) -> CoreBrain:
        brain = self._brains.get(room_id)
        if brain is None:
            brain = self._brains[room_id] = self._brain_for(room_id)

            def told(account: str, kind: str, text: str, label: str | None, duration_s: int | None) -> None:
                self._keep(asyncio.create_task(self._tell(room_id, account, text)))

            brain.set_notify_sink(told)
        return brain

    async def _tell(self, room_id: str, account: str, text: str) -> None:
        try:
            if await self._alone_with(room_id, account):
                await self._post(room_id, text, notify=True)
            else:
                log.warning("an announcement was not posted in %s: others are there now", room_id)
        except MatrixError as e:
            log.error("could not post an announcement in %s: %s", room_id, e)

    async def _answer(self, room_id: str, sender: str, text: str) -> None:
        try:
            if not await self._alone_with(room_id, sender):
                if (room_id, NOT_ALONE_NOTICE) not in self._said:
                    self._said.add((room_id, NOT_ALONE_NOTICE))
                    await self._post(room_id, NOT_ALONE_NOTICE)
                return
            if (closing := self._idle.pop(room_id, None)) is not None:
                closing.cancel()
            reply = await self._brain(room_id, sender).reply(text, [], self._access(sender))
            if reply.strip() and await self._alone_with(room_id, sender):  # asked again: somebody may have joined meanwhile
                await self._post(room_id, reply)
        except Exception as e:  # noqa: BLE001 - one message's failure must not stop the watcher; logged with the type only
            log.error("could not answer a message in %s: %s", room_id, type(e).__name__)
        finally:
            self._waiting[room_id] -= 1
            if not self._waiting[room_id] and room_id in self._brains:
                if (earlier := self._idle.pop(room_id, None)) is not None:  # a refused or failed message got here without
                    earlier.cancel()
                self._idle[room_id] = asyncio.get_running_loop().call_later(self._idle_s, self._hang_up, room_id)

    def _hang_up(self, room_id: str) -> None:
        self._idle.pop(room_id, None)
        if (brain := self._brains.pop(room_id, None)) is not None:
            self._keep(asyncio.create_task(brain.close()))

    async def _post(self, room_id: str, text: str, *, notify: bool = False) -> None:
        try:
            await self._c.send_notice(room_id, text, notify=notify)
        except MatrixError as e:
            log.error("could not post in %s: %s", room_id, e)

    async def close(self) -> None:
        for handle in self._idle.values():
            handle.cancel()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for brain in self._brains.values():
            await brain.close()
