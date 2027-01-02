"""In-memory WebSocket transport running the REAL ``CoreBrain`` against ``HouseholdBrain`` (zero sockets)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from typing import Any, cast

import aiohttp
from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.settings import CoreConfig
from onmysayso_protocol import messages as m
from onmysayso_voice.speakerid.picker import KnownBy

from evals.simhouse.house import SimConn, TurnRecord


class _FakeTransport:
    def get_extra_info(self, name: str) -> Any:
        if name == "peername":
            return ("127.0.0.1", 8765)
        return None


class _FakeConnection:
    transport = _FakeTransport()


class _FakeResponse:
    history: tuple[Any, ...] = ()
    connection = _FakeConnection()


class _InMemoryWs:
    """Minimal ``aiohttp.ClientWebSocketResponse`` talking to ``_InMemoryCoreServer`` in memory."""

    def __init__(self, on_client_send: Callable[[str], None], on_close: Callable[[], None]) -> None:
        self._on_client_send = on_client_send
        self._on_close = on_close
        self._rx: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.closed = False
        self._response = _FakeResponse()

    def push_server_text(self, text: str) -> None:
        if not self.closed:
            self._rx.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, text, None))

    def push_closed(self) -> None:
        if not self.closed:
            self.closed = True
            self._rx.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))

    async def send_str(self, data: str) -> None:
        if self.closed:
            raise aiohttp.ClientConnectionError("socket closed")
        self._on_client_send(data)

    async def receive(self) -> aiohttp.WSMessage:
        return await self._rx.get()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._rx.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))
            self._on_close()


class _InMemoryWsSession:
    def __init__(self, server: InMemoryCoreServer) -> None:
        self._server = server
        self.closed = False
        self.trust_env = False

    async def ws_connect(self, url: str, **_: Any) -> _InMemoryWs:
        del url
        return self._server.accept()

    async def close(self) -> None:
        self.closed = True


class _WsServerConn(SimConn):
    """``SimConn`` that forwards notify and stoppable state frames down an ``_InMemoryWs``."""

    def __init__(
        self,
        ws: _InMemoryWs,
        account: str,
        room: str,
        on_notify: Callable[[str, m.Notify], None],
        *,
        in_house: bool = True,
        satellite_kind: str | None = None,
    ) -> None:
        super().__init__(account, room, on_notify, in_house=in_house, satellite_kind=satellite_kind)
        self._ws = ws

    async def send_stoppable(self, running: bool, here: bool) -> None:
        await super().send_stoppable(running, here)
        self._ws.push_server_text(json.dumps({"type": "program.state", "running": running, "here": here}))

    async def send_msg(self, msg: Any) -> None:
        await super().send_msg(msg)
        if isinstance(msg, m.Notify):
            self._ws.push_server_text(m.encode(msg))

    async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
        await super().error(code, msg, turn_id)
        self._ws.push_server_text(json.dumps({"type": "error", "code": code, "message": msg, "turn_id": turn_id}))


class InMemoryCoreServer:
    """Protocol-v1 in-memory server wired directly to a real ``HouseholdBrain``."""

    def __init__(
        self,
        brain: Any,
        hh_dev: Any,
        room: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        in_house: bool = True,
        satellite_kind: str | None = None,
    ) -> None:
        self.brain = brain
        self.hh_dev = hh_dev
        self.room = room
        self._clock = clock
        self._in_house = in_house
        self._satellite_kind = satellite_kind
        self.server_reachable = True
        self.ever_disconnected = False
        self.reconnect_count = 0
        self.turns: list[TurnRecord] = []
        self.announcements: list[tuple[str, str, str]] = []
        self._seen_notify: set[str] = set()
        self._sockets: dict[int, tuple[_InMemoryWs, _WsServerConn | None, list[asyncio.Task[None]]]] = {}
        self._session_seq = 0

    def _on_notify(self, account: str, msg: m.Notify) -> None:
        if msg.notify_id in self._seen_notify:
            return
        self._seen_notify.add(msg.notify_id)
        self.announcements.append((account, self.room, msg.text))

    def accept(self) -> _InMemoryWs:
        if not self.server_reachable:
            raise aiohttp.ClientConnectionError("simulated core down")
        reconnecting = self.ever_disconnected
        key: int = 0
        tasks: list[asyncio.Task[None]] = []

        def on_send(raw: str) -> None:
            task = asyncio.create_task(self._handle_frame(key, raw))
            tasks.append(task)
            task.add_done_callback(lambda t: tasks.remove(t) if t in tasks else None)

        def on_close() -> None:
            entry = self._sockets.pop(key, None)
            if entry is not None:
                _w, conn, pending = entry
                for t in pending:
                    t.cancel()
                if conn is not None:
                    self.brain.on_disconnect(self.hh_dev, conn)

        ws = _InMemoryWs(on_send, on_close)
        key = id(ws)
        self._sockets[key] = (ws, None, tasks)
        if reconnecting:
            self.reconnect_count += 1
        return ws

    async def _handle_frame(self, key: int, raw: str) -> None:
        entry = self._sockets.get(key)
        if entry is None:
            return
        ws, conn, tasks = entry
        data = json.loads(raw)
        mtype = data.get("type")

        if mtype == "hello":
            self._session_seq += 1
            hello_ok = m.HelloOk(
                protocol=1,
                session=f"sim-ws-{self._session_seq}",
                mode="normal",
                guest=False,
                child=False,
                user=None,
                features=["speaker_attestation", "voice_session"],
            )
            ws.push_server_text(m.encode(hello_ok))
            return

        if mtype == "speaker.identify":
            acct = str(data.get("account", "")).strip().lower()
            if conn is None:
                conn = _WsServerConn(ws, acct, self.room, self._on_notify, in_house=self._in_house, satellite_kind=self._satellite_kind)
                self._sockets[key] = (ws, conn, tasks)
                await self.brain.on_connect(self.hh_dev, conn)
            msg = m.SpeakerIdentify(account=acct, score=data.get("score"), method=str(data.get("method", "account")))
            await self.brain.on_speaker_message(self.hh_dev, conn, msg)
            ws.push_server_text(m.encode(m.SpeakerState(account=acct, state="identified", reason="ok")))
            return

        if conn is None:
            return

        if mtype == "listen.start":
            await self.brain.on_listen_start(self.hh_dev, conn, str(data.get("source", "wake")))
            return
        if mtype == "listen.end":
            await self.brain.on_listen_end(self.hh_dev, conn)
            return
        if mtype == "turn.start":
            turn_id = str(data["turn_id"])
            text = str(data.get("text") or "")
            sp_raw = data.get("speaker") or {}
            acct = str(sp_raw.get("account") or conn.account).strip().lower()
            chk_raw = sp_raw.get("check")
            v_raw = sp_raw.get("voice")
            speaker = m.TurnSpeaker(
                account=acct,
                check=m.InlineSpeakerCheck(score=chk_raw.get("score"), mixed=bool(chk_raw.get("mixed")))
                if isinstance(chk_raw, dict)
                else None,
                voice=m.parse_voice_wire(v_raw),
                others_listening=sp_raw.get("others_listening"),
                company=sp_raw.get("company"),
            )
            started = self._clock()
            await self.brain.on_turn_start(self.hh_dev, conn, turn_id, speaker)
            from onmysayso_memory.memory import Privacy

            turn_mode = Privacy().resolve(text)
            parts: list[str] = []
            first_word_s: float | None = None
            async for delta in self.brain.reply(
                conn=conn,
                device=self.hh_dev,
                turn_id=turn_id,
                text=text,
                mode=turn_mode,
                guest=False,
                child=False,
                speaker=speaker,
                privacy_hint=data.get("privacy_hint"),
                listening_mode=data.get("listening_mode"),
                reply_max_words=data.get("reply_max_words"),
                turn_source=data.get("turn_source"),
                spoken_question=data.get("spoken_question"),
            ):
                if first_word_s is None and delta.strip():
                    first_word_s = self._clock() - started
                parts.append(delta)
                ws.push_server_text(json.dumps({"type": "reply.text", "turn_id": turn_id, "delta": delta}))
            ignored = self.brain.take_ignored(acct, turn_id)
            verbatim = self.brain.take_verbatim(acct, turn_id)
            game_active, program_running = self.brain.take_turn_flags(acct, turn_id)
            ws.push_server_text(
                m.encode(
                    m.ReplyDone(
                        turn_id=turn_id,
                        reason="complete",
                        verbatim=verbatim or None,
                        ignored=ignored or None,
                        game_active=game_active,
                        program_running=program_running,
                    )
                )
            )
            self.turns.append(
                TurnRecord(
                    turn_id=turn_id,
                    account=acct,
                    text=text,
                    turn_source=data.get("turn_source"),
                    known_by=speaker.voice.how if speaker.voice else None,
                    nearest=(speaker.voice.nearest or "") if speaker.voice else "",
                    limit=data.get("privacy_hint"),
                    ignored=ignored,
                    reply="".join(parts),
                    started_s=started,
                    first_word_s=first_word_s,
                    finished_s=self._clock() - started,
                )
            )
            await self.brain.on_turn_done(self.hh_dev, conn)

    def disconnect(self) -> None:
        self.server_reachable = False
        self.ever_disconnected = True
        for key in list(self._sockets):
            ws, conn, tasks = self._sockets.pop(key)
            for t in tasks:
                t.cancel()
            if conn is not None:
                self.brain.on_disconnect(self.hh_dev, conn)
            ws.push_closed()

    def restore_server(self) -> None:
        self.server_reachable = True

    async def shutdown(self) -> None:
        self.disconnect()
        await self.brain.shutdown()


class RealCoreBridge:
    """Runs the REAL ``onmysayso_client.core_brain.CoreBrain`` over ``InMemoryCoreServer``."""

    accepts_check = True
    accepts_voice_context = True
    accepts_known_by = True
    accepts_others_listening = True
    accepts_company = True
    accepts_turn_source = True
    accepts_spoken_question = True
    knows_voice_sessions = True

    def __init__(
        self,
        brain: Any,
        hh_dev: Any,
        room: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        in_house: bool = True,
        satellite_kind: str | None = None,
    ) -> None:
        self.brain = brain
        self.hh_dev = hh_dev
        self.room = room
        self._clock = clock
        self.server = InMemoryCoreServer(brain, hh_dev, room, clock=clock, in_house=in_house, satellite_kind=satellite_kind)
        self._session = _InMemoryWsSession(self.server)
        cfg = CoreConfig(
            url="ws://127.0.0.1:8765/ws",
            device_id=hh_dev.device_id,
            token_env="SIM_TOKEN",
            connect_timeout_s=2.0,
            turn_timeout_s=10.0,
            heartbeat_s=30.0,
        )
        self.core_brain = CoreBrain(cfg, "sim-token", room=room, in_house=in_house, satellite_kind=satellite_kind)
        self.core_brain._session = self._session  # type: ignore[assignment]
        self.turns: list[TurnRecord] = self.server.turns
        self.announcements: list[tuple[str, str, str]] = self.server.announcements
        self._closed = False

    @property
    def reconnect_count(self) -> int:
        return self.server.reconnect_count

    @property
    def core_down(self) -> bool:
        return not self.server.server_reachable

    def disconnect(self) -> None:
        self.server.disconnect()

    def restore_server(self) -> None:
        self.server.restore_server()

    async def ensure_connected(self, account: str) -> str | None:
        return await self.core_brain.ensure_connected(account)

    def set_notify_sink(self, sink: Any) -> None:
        self.core_brain.set_notify_sink(sink)

    def set_household_notify_sink(self, sink: Any) -> None:
        self.core_brain.set_household_notify_sink(sink)

    def notify_state(self, account: str, notify_id: str, state: str) -> None:
        self.core_brain.notify_state(account, notify_id, state)

    def take_ignored(self, identity: str) -> bool:
        return self.core_brain.take_ignored(identity)

    def take_verbatim(self, identity: str) -> bool:
        return self.core_brain.take_verbatim(identity)

    def turn_flags(self, identity: str) -> tuple[bool, bool]:
        return self.core_brain.turn_flags(identity) or (False, False)

    def plays_here(self) -> bool:
        return self.core_brain.plays_here()

    def take_listening_mode(self, identity: str) -> str | None:
        return self.core_brain.take_listening_mode(identity)

    def listen_start(self, identity: str, source: str = "wake") -> None:
        self.core_brain.listen_start(identity, source)

    def listen_end(self) -> None:
        self.core_brain.listen_end()

    async def reply(
        self,
        text: str,
        history: list[dict[str, str]],
        access: Any,
        *,
        check: Any = None,
        listening_mode: str | None = None,
        reply_max_words: int | None = None,
        turn_source: str | None = None,
        spoken_question: str | None = None,
        known_by: KnownBy | None = None,
        others_listening: bool = False,
        company: str | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_interim: Callable[[str], None] | None = None,
    ) -> str:
        started = self._clock()
        acct = (access.person or "").strip().lower()
        before = len(self.server.turns)
        hold_fn = getattr(self._clock, "hold", None)
        hold: contextlib.AbstractContextManager[Any] = (
            cast(contextlib.AbstractContextManager[Any], hold_fn()) if callable(hold_fn) else contextlib.nullcontext()
        )
        with hold:
            out = await self.core_brain.reply(
                text,
                history,
                access,
                check=check,
                listening_mode=listening_mode,
                reply_max_words=reply_max_words,
                turn_source=turn_source,
                spoken_question=spoken_question,
                known_by=known_by,
                others_listening=others_listening,
                company=company,
                on_delta=on_delta,
                on_interim=on_interim,
            )
        if len(self.server.turns) == before:
            now = self._clock()
            self.server.turns.append(
                TurnRecord(
                    turn_id=f"core-down-{before + 1}",
                    account=acct,
                    text=text,
                    turn_source=turn_source,
                    known_by=known_by.how if known_by else None,
                    nearest=known_by.nearest if known_by else "",
                    limit=None,
                    ignored=False,
                    reply=out,
                    started_s=started,
                    first_word_s=now - started,
                    finished_s=now - started,
                    core_down=True,
                )
            )
        return out

    async def game_timeout(self, identity: str) -> str:
        return await self.core_brain.game_timeout(identity)

    async def close(self) -> None:
        return None

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.core_brain.close()
        await self.server.shutdown()
