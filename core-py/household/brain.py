"""In-process household brain wiring ``librarian_tools.agent.Agent`` into ``web_client.server``.

Runs ``HouseholdAgent`` (subclass of ``librarian_tools.agent.Agent``) over ``AbortableOpenAIToolChat`` in a daemon
worker thread feeding an ``asyncio.Queue``, enforces ``turn_deadline_s`` around the whole turn with
``asyncio.wait_for``, aborts the active HTTP connection on cancel or timeout, persists memory in ``LogMemory`` and
timers in ``PersistentTimerScheduler`` under ``state_dir``, and enforces ``TurnAccess`` on routing, memory, offered
tools, and tool dispatch.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from librarian_memory.memory import Event, LogMemory, MemoryPolicy, Viewer, most_restrictive
from librarian_tools.agent import FILLERS, Agent
from librarian_tools.ha import OFFICE_LIGHT, OFFICE_LIGHTS, WEATHER_ENTITY, HaClient, HaError
from librarian_tools.logic import describe_timers, weather_say
from librarian_tools.tools import ToolContext
from librarian_voice.speakerid.access import Cap, TurnAccess
from web_client.devices import Device
from web_client.mock_brain import GUEST_MARKER
from web_client.server import Config

from household.authority import access_for_turn, dispatch_tool, may_use_hosted, offered_tools
from household.config import DeviceRecord, HouseholdConfig
from household.llm import AbortableOpenAIToolChat, BrainError, CancelHandle, TurnCancelled
from household.memory_view import ConnectionHistory, HistoryTurn, memory_for_turn
from household.timers import DeviceTimers, NotifyTarget, PersistentTimerScheduler

log = logging.getLogger("core_py.brain")


@dataclass
class _AssistantComponents:
    ha: HaClient
    child: bool


class _AssistantAdapter:
    """Minimal ``assistant`` surface expected by ``librarian_tools.tools`` (``.timers``, ``.c.ha``, ``._weather``)."""

    def __init__(self, timers: DeviceTimers, ha: HaClient, *, child: bool) -> None:
        self.timers = timers
        self.c = _AssistantComponents(ha=ha, child=child)

    def _weather(self) -> str:
        try:
            return weather_say(self.c.ha.state(WEATHER_ENTITY))
        except HaError as e:
            return f"error: could not read weather: {type(e).__name__}: {str(e)[:120]}"


@dataclass
class _TurnLog:
    ms: dict[str, float] = field(default_factory=dict)
    route: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    tool_results: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)


@dataclass
class _ConnState:
    session_id: str
    device_id: str
    history: ConnectionHistory


class HouseholdAgent(Agent):
    """``Agent`` subclass that enforces ``TurnAccess`` on routing/tools and propagates LLM failures."""

    def run_turn(
        self,
        command: str,
        *,
        access: TurnAccess,
        mode: str,
        guest: bool,
        child: bool,
        turn_id: str,
        turn_log: _TurnLog,
        cancel: CancelHandle,
        viewer: Viewer,
        use_hosted: bool,
        private_context: bool = False,
    ) -> Iterator[str]:
        """``viewer`` and ``use_hosted`` are decided once per turn in ``HouseholdBrain.reply`` (the tool-side timer view
        uses the same viewer), so the prompt, the tools and the route can never disagree about who is reading."""
        t0 = time.perf_counter()
        # A normal-mode turn whose prompt carries someone's private content is private for tools and storage.
        private = mode != "normal" or private_context
        no_store = mode == "off_the_record"
        order = [m for m in ([self.hosted, self.local] if use_hosted else [self.local]) if m is not None]
        if not order:
            raise BrainError("no LLM endpoint configured")

        ctx = ToolContext(
            self.assistant,
            self.memory,
            self.user,
            self.memory._session or "",
            private=private,
            no_store=no_store,
            turn_id=turn_id,
            guest=guest,
            child=child,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt(viewer, command, turn_log)},
            {"role": "user", "content": command},
        ]
        turn_log.route["tools"] = []
        turn_log.tool_results = []
        said = False
        filler_done = False
        llm = order.pop(0)
        step = 0

        while step < self.max_steps:
            if cancel.is_set():
                raise TurnCancelled("turn cancelled")
            last = step == self.max_steps - 1
            tools = [] if last else [x.schema() for x in offered_tools(access=access, private=private, child=child)]
            if last and step:
                messages.append({
                    "role": "system",
                    "content": "Step limit reached: answer now from what you have, without tools.",
                })
            text: list[str] = []
            calls: list[dict[str, Any]] = []
            ts = time.perf_counter()
            try:
                for kind, val in llm.chat(messages, tools, cancel=cancel):
                    if cancel.is_set():
                        raise TurnCancelled("turn cancelled")
                    if kind == "text":
                        if "first_token" not in turn_log.ms:
                            turn_log.ms["first_token"] = (time.perf_counter() - t0) * 1000
                        turn_log.route["llm"] = getattr(llm, "name", "?")
                        text.append(val)
                        said = True
                        yield val
                    else:
                        calls = val
            except TurnCancelled:
                raise
            except BrainError as e:
                turn_log.notes.append(f"llm {getattr(llm, 'name', '?')} failed: {type(e).__name__}")
                log.warning("brain llm failed: %s", type(e).__name__)
                if order and not text:
                    llm = order.pop(0)
                    continue
                raise

            turn_log.ms[f"llm_step{step}"] = (time.perf_counter() - ts) * 1000
            step += 1
            if not calls:
                break
            if last:
                break
            if not said and not filler_done:
                for c in calls:
                    if c["name"] in FILLERS:
                        filler_done = True
                        yield FILLERS[c["name"]]
                        break
            messages.append({
                "role": "assistant",
                "content": "".join(text) or None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                    }
                    for c in calls
                ],
            })
            for c in calls:
                if cancel.is_set():
                    raise TurnCancelled("turn cancelled")
                out = dispatch_tool(c["name"], c["args"], ctx, access=access)
                turn_log.route["tools"].append(c["name"])
                turn_log.tool_results.append((c["name"], c["args"], out))
                messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": out})

        turn_log.route["steps"] = step
        if not said:
            yield "Sorry, I don't have an answer for that."


def _holds_private(memory: Any, viewer: Viewer, command: str) -> bool:
    """True if ``viewer`` reads anything a household-level reader (same profile, not local) would not: private or
    off-the-record events, remembered facts or timer labels. Such a turn must not offer network tools (nothing may leave
    the house) and its reply is private too. A hosted viewer is never local, so it holds nothing private."""
    if not viewer.local:
        return False
    public = Viewer(viewer.profile, local=False, guest=viewer.guest)

    def seen(v: Viewer) -> tuple[Any, ...]:
        hits = [] if v.guest else memory.search(command, v, "person", 3)
        return (
            memory.profile(v),
            tuple(memory.open_items(v)),
            tuple((e.kind, e.text) for e in memory.recent(v)),
            tuple((e.kind, e.text) for e in hits),
        )

    return seen(viewer) != seen(public)


def _open_timer_items(scheduler: PersistentTimerScheduler, device_id: str, viewer: Viewer) -> list[str]:
    rem = scheduler.remaining(device_id, viewer=viewer)
    return [describe_timers(rem)] if rem else []


class HouseholdBrain:
    """Real in-process brain hook plugged into ``web_client.server.Config.brain``."""

    def __init__(self, cfg: HouseholdConfig) -> None:
        self._cfg = cfg
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, DeviceRecord] = cfg.device_records()
        self._ha = HaClient(
            token=cfg.ha.token,
            url=cfg.ha.url,
            dry_run=cfg.ha.dry_run,
            allowlist=OFFICE_LIGHTS,
            office_light=OFFICE_LIGHT,
            timeout=min(5.0, max(1.0, cfg.turn_deadline_s)),
        )
        self._log_memory = LogMemory(cfg.state_dir / "memory.sqlite")
        self._memory_policy = MemoryPolicy(self._log_memory)
        self.timers = PersistentTimerScheduler(cfg.state_dir / "timers.sqlite", time_scale=cfg.time_scale)

        llm_timeout = max(1.0, cfg.turn_deadline_s + 1.0)
        self._local_llm = AbortableOpenAIToolChat(
            cfg.llm.model, cfg.llm.url, api_key=cfg.llm.api_key, timeout=llm_timeout, label_prefix="local"
        )
        self._hosted_llm = (
            AbortableOpenAIToolChat(
                cfg.hosted.model, cfg.hosted.url, api_key=cfg.hosted.api_key, timeout=llm_timeout, label_prefix="hosted"
            )
            if cfg.hosted is not None and cfg.hosted.prefer
            else None
        )
        self._sessions: dict[int, _ConnState] = {}

    async def startup(self) -> None:
        self.timers.start(asyncio.get_running_loop())

    async def shutdown(self) -> None:
        await self.timers.shutdown()
        self._memory_policy.flush()
        self._memory_policy.close()
        self._log_memory.db.close()

    async def on_connect(self, device: Device, conn: NotifyTarget) -> None:
        if not self.timers.started:
            self.timers.start(asyncio.get_running_loop())
        self._sessions[id(conn)] = _ConnState(
            session_id="s-" + uuid.uuid4().hex[:8],
            device_id=device.device_id,
            history=ConnectionHistory(),
        )
        await self.timers.register_connection(device.device_id, conn)

    def on_disconnect(self, device: Device, conn: NotifyTarget) -> None:
        self._sessions.pop(id(conn), None)
        self.timers.unregister_connection(device.device_id, conn)

    async def on_turn_done(self, device: Device, conn: NotifyTarget) -> None:
        await self.timers.deliver_due(device.device_id)

    def _conn_state(self, device: Device, conn: Any) -> _ConnState:
        st = self._sessions.get(id(conn))
        if st is None:
            st = _ConnState(
                session_id="s-" + uuid.uuid4().hex[:8],
                device_id=device.device_id,
                history=ConnectionHistory(),
            )
            self._sessions[id(conn)] = st
        return st

    async def reply(
        self,
        *,
        conn: Any,
        device: Device,
        turn_id: str,
        text: str,
        mode: str,
        guest: bool,
        child: bool,
    ) -> AsyncIterator[str]:
        """Run one household turn in a worker thread, streaming deltas within ``turn_deadline_s``."""
        # Defence in depth: the server passes the effective flag, but a shared or unlinked device is a guest whatever
        # the caller said, so a caller that forgets the device part cannot raise the turn's access.
        guest = guest or device.guest
        rec = self._records.get(device.device_id)
        ceiling = rec.ceiling if rec is not None else "unknown"
        user = rec.user if rec is not None else None
        # ``guest`` is already the effective flag (device is shared/unlinked, or the client said so). Pass it whole:
        # dropping the device part left a shared device with the household caps (memory tools) on a guest turn.
        access = access_for_turn(ceiling=ceiling, user=user, guest_hint=guest)
        if not guest:
            mode = most_restrictive(mode, access.privacy_floor)  # no hosted models for this tier: at least private

        state = self._conn_state(device, conn)
        no_store = mode == "off_the_record"
        memory_view = memory_for_turn(
            self._memory_policy,
            state.history,
            session_id=state.session_id,
            access=access,
            no_store=no_store,
            guest=guest,
            open_items_fn=lambda v: _open_timer_items(self.timers, device.device_id, v),
        )
        said_by = access.person or "household"
        use_hosted = may_use_hosted(
            access=access, mode=mode, guest=guest, prefer_hosted=self._hosted_llm is not None
        )
        # Hosted turns never see person-private events or timer labels; local turns see their own if allowed.
        viewer = Viewer(said_by, local=not use_hosted, guest=guest)
        # A local turn that reads private or off-the-record content is private even in normal mode: no network tools,
        # and its reply (which may repeat that content) is stored person-visible, never household-visible.
        private_context = mode != "normal" or _holds_private(memory_view, viewer, text)
        cancel = CancelHandle()
        dev_timers = DeviceTimers(
            self.timers,
            device.device_id,
            viewer=viewer,
            visibility="person" if private_context else "household",
            ephemeral=no_store or guest,  # an off-the-record or guest timer label is never written to disk
            cancel=cancel,
        )
        assistant = _AssistantAdapter(timers=dev_timers, ha=self._ha, child=child)
        agent = HouseholdAgent(
            hosted=self._hosted_llm,
            local=self._local_llm,
            memory=memory_view,  # type: ignore[arg-type]
            assistant=assistant,
            user=said_by,
            guest=guest,
        )

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        turn_log = _TurnLog()

        def _put(item: tuple[str, Any]) -> None:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(q.put_nowait, item)
                except RuntimeError:
                    return

        def _worker() -> None:
            gen = agent.run_turn(
                text,
                access=access,
                mode=mode,
                guest=guest,
                child=child,
                turn_id=turn_id,
                turn_log=turn_log,
                cancel=cancel,
                viewer=viewer,
                use_hosted=use_hosted,
                private_context=private_context,
            )
            try:
                for delta in gen:
                    if cancel.is_set():
                        break
                    _put(("delta", delta))
                if not cancel.is_set():
                    _put(("done", None))
            except TurnCancelled:
                pass
            except Exception as exc:  # noqa: BLE001 - worker error forwarded to event loop to emit reply.done{error}
                if not cancel.is_set():
                    _put(("error", exc))
            finally:
                gen.close()

        worker = threading.Thread(target=_worker, daemon=True, name=f"hh-turn-{turn_id}")
        worker.start()

        deadline = loop.time() + self._cfg.turn_deadline_s
        chunks: list[str] = []
        sent_guest_prefix = False
        finished = False
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError("turn deadline exceeded")
                kind, val = await asyncio.wait_for(q.get(), timeout=remaining)
                if kind == "delta":
                    piece = str(val)
                    if guest and not sent_guest_prefix:
                        sent_guest_prefix = True
                        piece = GUEST_MARKER + piece
                    chunks.append(piece)
                    yield piece
                elif kind == "done":
                    finished = True
                    break
                elif kind == "error":
                    # not finished: the client is told the turn failed, so the finally rolls its timers back
                    raise BrainError(type(val).__name__) from val
        finally:
            if not finished:
                dev_timers.rollback()  # aborts the turn, then removes timers it made: the client was told it failed

        reply_text = "".join(chunks)
        vis = "person" if private_context else "household"
        state.history.add(HistoryTurn(
            user_text=text,
            reply_text=reply_text,
            said_by=said_by,
            visibility=vis,
            no_store=no_store,
            guest=guest,
        ))
        if not no_store and not guest and access.allows(Cap.MEMORY_WRITE):
            memory_view.append(Event(
                session_id=state.session_id,
                said_by=said_by,
                kind="utterance",
                text=text,
                turn_id=turn_id,
                visibility=vis,
            ))
            memory_view.append(Event(
                session_id=state.session_id,
                said_by=said_by,
                kind="assistant",
                text=reply_text,
                turn_id=turn_id,
                visibility=vis,
            ))
            await asyncio.to_thread(memory_view.flush)


def build_household_config(hh_cfg: HouseholdConfig, *, host: str = "127.0.0.1", port: int = 8765) -> Config:
    """Build a ``web_client.server.Config`` wired with ``HouseholdBrain`` and devices from ``hh_cfg``."""
    origins = frozenset({f"http://localhost:{port}", f"http://127.0.0.1:{port}"})
    if host not in ("127.0.0.1", "localhost"):
        origins = origins | frozenset({f"http://{host}:{port}"})
    return Config(
        devices=hh_cfg.web_devices(),
        allowed_origins=origins,
        time_scale=hh_cfg.time_scale,
        delay_s=0.0,
        brain=HouseholdBrain(hh_cfg),
    )
