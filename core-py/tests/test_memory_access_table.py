"""End-to-end pinning table for ``core-py/household/brain.py``'s inline memory, visibility, and request-log gates.

Drives REAL turns through ``create_app(build_household_config(...))`` over its ASGI WebSocket handler with:
- in-process scripted models on ``brain._local_llm`` / ``brain._hosted_llm`` (no HTTP, no sockets),
- ``ha.home_tool=false`` and ``ha.dry_run=true`` (no Home Assistant calls),
- real ``LogMemory`` or real ``ZoneRegistry`` configs written under ``tmp_path``,
- real ``ForgetRequest`` flows against seeded SQLite events,
- real ``TurnMcp`` / ``McpHub`` with an in-process fake ``McpClient`` (no subprocesses, no network).

Pins what these inline gates in ``core-py/household/brain.py`` do today:
- ``storable``, ``turn_visibility``, ``may_log``, ``zone_refuses``,
- ``keeps_all`` / ``may_trace`` (including window taint and recovery),
- the ``RequestLog.write`` gate,
- the final ``memory_view.append`` guard (including ``forgetting.quiet``, ``turn_mcp.quiet``, ``unsure_whose``),
- ``allow_core_private_lookup`` and ``disallow_private_reads`` timing relative to ``allow_core_private()``.

Regenerating the checked-in expected table after an intentional behaviour change::

    uv run python core-py/tests/test_memory_access_table.py --write

Then inspect ``git diff --no-ext-diff core-py/tests/memory_access_table.expected.json``.

Gaps / not pinned here (see final report):
- Remote memory zones (``engine = "honcho"`` / ``_is_remote``): disabled unless ``allow_honcho=true`` and require a
  remote backend; no in-process Honcho stub exists in this harness.
- HTTP transport details (``AbortableOpenAIToolChat`` key redaction, streaming SSE errors): bypassed by the in-process
  model stub; tested separately in ``test_request_log.py`` (which uses loopback HTTP).
- ``TurnMemoryView.forget`` failure/partial-delete paths, ``ForgetRequest`` >5 matches, and ``turn_mcp`` server-error
  / timeout paths.
- ``context_private`` triggered via ``profile()`` or ``open_items()`` (pinned here via a seeded ``visibility="person"``
  event seen by ``recent()`` / ``search()``).
- Cross-connection concurrency (e.g. a second turn on the same connection going off the record between worker start
  and turn end): same-connection timing is pinned via ``otr_lands_mid_turn_se*`` in ``edges``; cross-connection
  concurrency is not applicable because histories are per connection.
- Cut-short turn history write on mid-turn tool changes (``changing`` path at ``brain.py`` line 2046) is not
  separately triggered; the second ``history.add`` gate is pinned via ``cut_*`` in ``edges`` using a failing tool
  call and partial reply followed by timeout.
- ``turn_deadline_s`` timeout and ``speaker.check`` mid-turn demotion are pinned with deterministic Events/deadlines;
  exact timing of worker shutdown is not asserted.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import re
import sqlite3
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
EXPECTED_PATH = HERE / "memory_access_table.expected.json"
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from household.authority import Cap  # noqa: E402
from household.brain import build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.mcp_tools import Definition, McpHub  # noqa: E402
from household.memory_view import MAX_HISTORY_TURNS, HistoryTurn  # noqa: E402
from onmysayso_memory.memory import Event  # noqa: E402
from onmysayso_tools.mcp import McpAnswer  # noqa: E402
from web_client.server import create_app  # noqa: E402

# Generic synthetic identities only: no real names, emails, or addresses.
ACCT_ADULT = "@acct_a:example.invalid"
ACCT_CHILD = "@acct_c:example.invalid"
ROOM = "!room_a:example.invalid"
TOKEN_HASH = hashlib.sha256(b"gw-tok").hexdigest()
DEV_TOKEN_HASH = hashlib.sha256(b"dev-tok").hexdigest()

PRIV_MARKER = "cedar-vault-note"
OWN_PRIV_MARKER = "birch-pocket-note"
HH_MARKER = "maple-shelf-note"
EXT_MARKER = "external-mcp-payload"
OTR_MARKER = "quiet-lantern-note"

SECTIONS = ("core", "private_ctx", "read_scope", "forget", "mcp", "window", "device", "edges")

# -------------------------------------------------------------------------- in-process stubs (no sockets, no threads)


class _StubModel:
    """In-process LLM matching ``AbortableOpenAIToolChat.chat`` and populating ``cancel.trace``."""

    def __init__(
        self,
        name: str,
        script: Callable[[list[dict[str, Any]], list[dict[str, Any]]], list[tuple[str, Any]]] | None = None,
    ) -> None:
        self.name = name
        self._script = script
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancel: Any = None,
        **_kw: Any,
    ) -> Iterator[tuple[str, Any]]:
        tool_names = [t["function"]["name"] for t in tools]
        self.calls.append({"messages": messages, "tools": tool_names})
        if self._script is not None:
            steps = self._script(messages, tools)
        else:
            steps = [("text", "Acknowledged.")]
        trace_call = None
        if cancel is not None and cancel.trace is not None:
            trace_call = cancel.trace.start(
                model=self.name,
                url="http://stub.invalid/v1",
                body=json.dumps({"messages": messages, "tools": tool_names}),
            )
        for kind, val in steps:
            if trace_call is not None:
                if kind == "text":
                    trace_call.heard(text=val)
                elif kind == "tool_calls":
                    trace_call.heard(calls=val)
            yield kind, val
        if trace_call is not None:
            trace_call.end()


class _FakeMcpClient:
    """In-process MCP client returning deterministic ``McpAnswer`` payloads."""

    def __init__(self, text: str = EXT_MARKER, failed: bool = False) -> None:
        self.text = text
        self.failed = failed
        self.called: list[tuple[str, dict[str, Any]]] = []

    def call_tool(self, name: str, args: dict[str, Any], timeout: float, stopped: Any = None) -> McpAnswer:
        del timeout, stopped
        self.called.append((name, dict(args)))
        return McpAnswer(text=self.text, failed=self.failed)

    def close(self) -> None:
        return None


class _Conn:
    """Minimal ASGI WebSocket driver for ``web_client.server.create_app``."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._in: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._out: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._n = 0
        self.task: asyncio.Task[None] | None = None

    async def _send(self, obj: dict[str, Any]) -> None:
        await self._in.put({"type": "websocket.receive", "text": json.dumps(obj)})

    async def _recv(self) -> dict[str, Any]:
        ev = await asyncio.wait_for(self._out.get(), 5.0)
        return json.loads(ev["text"]) if ev.get("text") else ev

    async def open_gateway(self, *, smoke: bool = False, identify: tuple[str, str, float] | None = None) -> None:
        await self._in.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(
            self._app(
                {
                    "type": "websocket",
                    "path": "/ws",
                    "query_string": b"",
                    "headers": [],
                    "scheme": "wss",
                    "subprotocols": [],
                    "client": ("stub", 0),
                },
                self._in.get,
                self._out.put,
            )
        )
        assert (await self._recv())["type"] == "websocket.accept"
        hello: dict[str, Any] = {
            "type": "hello",
            "protocol": 1,
            "device_id": "gw",
            "token": "gw-tok",
            "client_kind": "satellite",
            "room": ROOM,
            "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
        }
        if smoke:
            hello["smoke"] = True
        await self._send(hello)
        hello_resp = await self._recv()
        assert hello_resp["type"] == "hello.ok", hello_resp
        if identify is not None:
            account, method, score = identify
            await self._send({"type": "speaker.identify", "account": account, "method": method, "score": score})
            assert (await self._recv())["state"] == "identified"

    async def open_device(self, *, smoke: bool = False) -> None:
        await self._in.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(
            self._app(
                {
                    "type": "websocket",
                    "path": "/ws",
                    "query_string": b"",
                    "headers": [],
                    "scheme": "wss",
                    "subprotocols": [],
                    "client": ("stub", 0),
                },
                self._in.get,
                self._out.put,
            )
        )
        assert (await self._recv())["type"] == "websocket.accept"
        hello: dict[str, Any] = {
            "type": "hello",
            "protocol": 1,
            "device_id": "dev",
            "token": "dev-tok",
            "client_kind": "satellite",
            "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]},
        }
        if smoke:
            hello["smoke"] = True
        await self._send(hello)
        hello_resp = await self._recv()
        assert hello_resp["type"] == "hello.ok", hello_resp

    async def say(
        self,
        text: str,
        *,
        account: str | None = None,
        hint: str | None = None,
        voice: dict[str, Any] | None = None,
        allow_non_complete: bool = False,
    ) -> tuple[str, str]:
        self._n += 1
        msg: dict[str, Any] = {
            "type": "turn.start",
            "turn_id": f"t{self._n}",
            "input": "text",
            "text": text,
        }
        if account is not None:
            speaker: dict[str, Any] = {"account": account}
            if voice is not None:
                speaker["voice"] = voice
            msg["speaker"] = speaker
        if hint is not None:
            msg["privacy_hint"] = hint
        await self._send(msg)
        said = ""
        while True:
            ev = await self._recv()
            if ev.get("type") == "reply.text" and not ev.get("interim"):
                said += ev["delta"]
            if ev.get("type") == "reply.done":
                reason = ev["reason"]
                if not allow_non_complete:
                    assert reason == "complete", ev
                return said, reason

    async def close(self) -> None:
        await self._in.put({"type": "websocket.disconnect", "code": 1000})
        if self.task is not None:
            await asyncio.wait_for(self.task, 3.0)


# -------------------------------------------------------------------------- config & observation helpers


def _write_zone_files(tmp_path: Path, zone: str) -> tuple[dict[str, str], Path | None]:
    people_p = tmp_path / "people.toml"
    people_p.write_text(
        f'[people.person_a]\nprofile = "adult"\nmatrix = ["{ACCT_ADULT}"]\n'
        f'[people.child_a]\nprofile = "child"\nmatrix = ["{ACCT_CHILD}"]\n',
        encoding="utf-8",
    )
    zones_p = tmp_path / "zones.toml"
    if zone == "none":
        zones_p.write_text(
            'default_zone = "z"\n[zones.z]\nreaders = ["person_a", "child_a"]\nengine = "none"\n',
            encoding="utf-8",
        )
        return {"zones_path": str(zones_p), "people_path": str(people_p)}, None
    db_path = tmp_path / "zone.sqlite"
    allow_priv = "true" if zone == "keep" else "false"
    zones_p.write_text(
        'default_zone = "z"\n'
        "[zones.z]\n"
        'readers = ["person_a", "child_a"]\n'
        'engine = "log"\n'
        f"allow_person_private = {allow_priv}\n"
        "[zones.z.location]\n"
        'kind = "local"\n'
        f'path = "{db_path}"\n',
        encoding="utf-8",
    )
    return {"zones_path": str(zones_p), "people_path": str(people_p)}, db_path


def _db_events(brain: Any, zone_db: Path | None) -> list[tuple[str, str, str, str]]:
    """Return ``(kind, visibility, said_by, text)`` rows persisted in the active SQLite log."""
    path = zone_db if zone_db is not None else (brain._cfg.state_dir / "memory.sqlite")
    if zone_db is None and brain._zone_registry is not None:
        return []
    if not path.is_file():
        return []
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT kind, visibility, said_by, text FROM events ORDER BY id").fetchall()
    finally:
        conn.close()
    return [(str(k), str(v), str(s), str(t)) for k, v, s, t in rows]


def _request_log_entries(state_dir: Path) -> list[dict[str, Any]]:
    folder = state_dir / "request-log"
    if not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def _conn_state(brain: Any) -> Any:
    assert len(brain._sessions) == 1
    return next(iter(brain._sessions.values()))


def _all_history_turns(brain: Any) -> list[Any]:
    st = _conn_state(brain)
    return [t for h in st.histories.values() for t in h._turns]


def _classify_reply(text: str) -> str:
    if not text:
        return "empty"
    if "What it said is not kept" in text:
        return "mcp_redacted"
    if "Shall I do it?" in text:
        return "mcp_ask"
    if "Shall I forget" in text:
        return "forget_ask"
    if "forgotten that" in text or "forgotten those" in text:
        return "forget_done"
    if "hear a little more" in text:
        return "forget_more"
    if EXT_MARKER in text:
        return "ext_raw"
    return "plain"


def _make_config(
    tmp_path: Path,
    *,
    zone: str,
    save_requests: bool = True,
    save_everyone: bool = False,
    caps: str | list[str] = "all",
    child_memory: bool = False,
    local_is_private: bool = True,
    prefer_hosted: bool = False,
    device_guest: bool = False,
    turn_deadline_s: float = 5.0,
    mcp_cfg: dict[str, Any] | None = None,
    gateway_cfg: dict[str, Any] | None = None,
) -> tuple[Any, Any, Path | None]:
    zone_db: Path | None = None
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": turn_deadline_s,
        "devices": [
            {
                "device_id": "gw",
                "token_sha256": TOKEN_HASH,
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {
                    ACCT_ADULT: {"person": "person_a", "ceiling": "adult", "caps": caps},
                    ACCT_CHILD: {"person": "child_a", "ceiling": "child"},
                },
            },
            {
                "device_id": "dev",
                "token_sha256": DEV_TOKEN_HASH,
                "user": "person_a",
                "ceiling": "adult",
                "shared": device_guest,
            },
        ],
        "llm": {
            "url": "http://stub.invalid/v1",
            "model": "local-stub",
            "private_capable": local_is_private,
        },
        "ha": {"url": "http://ha.invalid", "token": "stub", "dry_run": True, "home_tool": False},
        "debug": {"save_requests": save_requests, "save_everyone": save_everyone},
    }
    if prefer_hosted:
        raw["hosted"] = {"url": "http://hosted.invalid/v1", "model": "hosted-stub", "prefer": True}
    if child_memory:
        raw["people"] = {"child_a": {"memory": True}}
    if zone != "default":
        mem_cfg, zone_db = _write_zone_files(tmp_path, zone)
        raw["memory"] = mem_cfg
    if mcp_cfg is not None:
        raw["mcp"] = mcp_cfg
    if gateway_cfg is not None:
        raw["gateway"] = gateway_cfg
    cfg = build_household_config(parse_config(raw, environ={}))
    return cfg, cfg.brain, zone_db


def _attach_fake_mcp(brain: Any, *, changes: bool = False, ask_first: bool = False, outside: bool = False) -> _FakeMcpClient:
    """Attach a real ``McpHub`` backed by an in-process fake client (no threads, no sockets)."""
    fake = _FakeMcpClient()
    assert brain._cfg.mcp is not None
    hub = McpHub(brain._cfg.mcp, brain._cfg.state_dir)
    srv = hub._servers["notes"]
    tool_cfg = srv.cfg.tools[0]
    srv._client = fake  # type: ignore[assignment]
    srv.problems = []
    srv.definitions = {
        tool_cfg.offered_as: Definition(
            description="stub notes tool",
            schema={"type": "object", "properties": {"id": {"type": "string"}}},
        )
    }
    assert changes == tool_cfg.changes and (not changes or ask_first == tool_cfg.ask_first) and outside == srv.cfg.outside
    brain._mcp = hub
    return fake


def _seed_event(brain: Any, zone: str, *, text: str, visibility: str, said_by: str = "person_a", kind: str = "remember") -> None:
    if zone == "none":
        return
    if zone == "default":
        policy = brain._memory_policy
    else:
        policy = brain._zone_policies["z"]
    policy.append(Event(session_id="seed", said_by=said_by, kind=kind, text=text, visibility=visibility))
    policy.flush()


def _new_history_turns(prev_hist: list[Any], hist_turns: list[Any]) -> list[Any]:
    """Return turns present in ``hist_turns`` that were not in ``prev_hist`` (by object identity).

    Callers must keep ``prev_hist`` alive until this returns so object ids cannot be reused after eviction/drop.
    """
    prev_ids = {id(t) for t in prev_hist}
    return [t for t in hist_turns if id(t) not in prev_ids]


def _summarize_turn(
    *,
    before_events: list[tuple[str, str, str, str]],
    after_events: list[tuple[str, str, str, str]],
    before_logs: int,
    logs: list[dict[str, Any]],
    hist_turns: list[Any],
    expected_heard: str,
    prev_hist: list[Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    new_events = after_events[len(before_events) :]
    new_logs = logs[before_logs:]
    new_hist = _new_history_turns(prev_hist or [], hist_turns)
    last_hist = new_hist[-1] if new_hist else None
    last_log = new_logs[-1] if new_logs else None
    out: dict[str, Any] = {
        "mem_n": len(new_events),
        "mem_kinds": [f"{k}:{v}:{s}" for k, v, s, _ in new_events],
        "hist": (
            {
                "added": True,
                "by": last_hist.said_by,
                "vis": last_hist.visibility,
                "no_store": last_hist.no_store,
                "guest": last_hist.guest,
                "storable": last_hist.storable,
                "refused": last_hist.refused,
                "reply": _classify_reply(last_hist.reply_text),
            }
            if last_hist is not None
            else {"added": False}
        ),
        "rlog": (
            {
                "n": len(new_logs),
                "person": last_log.get("person"),
                "outcome": last_log["outcome"],
                "heard": last_log.get("heard") == expected_heard,
                "reply": bool(last_log.get("reply")),
            }
            if last_log is not None
            else {"n": 0}
        ),
    }
    if extra:
        out.update(extra)
    return out


# -------------------------------------------------------------------------- scenario definitions

CORE_SPEAKERS = (
    "adult",
    "adult_private",
    "adult_otr",
    "adult_no_mem_w",
    "guest",
    "unrecognized",
    "assumed",
    "lowered_teen",
    "child",
    "child_own_mem",
)
CORE_ZONES = ("default", "keep", "no_priv", "none")
CORE_SAVE_EVERYONE = (False, True)
CORE_SMOKE = (False, True)

CORE_AXES: dict[str, tuple[Any, ...]] = {
    "speaker": CORE_SPEAKERS,
    "zone": CORE_ZONES,
    "save_everyone": CORE_SAVE_EVERYONE,
    "smoke": CORE_SMOKE,
}


def _speaker_setup(speaker: str) -> tuple[dict[str, Any], tuple[str, str, float] | None, str | None, str | None, dict[str, Any] | None]:
    """Return ``(cfg_kwargs, identify, turn_account, privacy_hint, voice)``."""
    caps_no_mw = [c.name for c in Cap if c.name and c is not Cap.MEMORY_WRITE]
    if speaker == "adult":
        return {}, (ACCT_ADULT, "both", 0.9), ACCT_ADULT, None, None
    if speaker == "adult_private":
        return {}, (ACCT_ADULT, "both", 0.9), ACCT_ADULT, "private", None
    if speaker == "adult_otr":
        return {}, (ACCT_ADULT, "both", 0.9), ACCT_ADULT, "off_the_record", None
    if speaker == "adult_no_mem_w":
        return {"caps": caps_no_mw}, (ACCT_ADULT, "both", 0.9), ACCT_ADULT, None, None
    if speaker == "guest":
        return {}, (ACCT_ADULT, "both", 0.9), ACCT_ADULT, "guest", None
    if speaker == "unrecognized":
        return {}, None, None, None, None
    if speaker == "assumed":
        return {}, (ACCT_ADULT, "both", 0.9), ACCT_ADULT, None, {"how": "session"}
    if speaker == "lowered_teen":
        return {}, (ACCT_ADULT, "both", 0.9), ACCT_ADULT, "teen", None
    if speaker == "child":
        return {}, (ACCT_CHILD, "both", 0.9), ACCT_CHILD, None, None
    if speaker == "child_own_mem":
        return {"child_memory": True}, (ACCT_CHILD, "both", 0.9), ACCT_CHILD, None, None
    raise ValueError(speaker)


async def _run_core_case(tmp_path: Path, speaker: str, zone: str, save_everyone: bool, smoke: bool) -> dict[str, Any]:
    cfg_kw, identify, acct, hint, voice = _speaker_setup(speaker)
    cfg, brain, zone_db = _make_config(tmp_path, zone=zone, save_everyone=save_everyone, **cfg_kw)
    brain._local_llm = _StubModel("local:local-stub")
    app = create_app(cfg)
    await brain.startup()
    try:
        conn = _Conn(app)
        await conn.open_gateway(smoke=smoke, identify=identify)
        try:
            before_ev = _db_events(brain, zone_db)
            before_logs = len(_request_log_entries(cfg.brain._cfg.state_dir))
            text = "Is the kitchen light on?"
            await conn.say(text, account=acct, hint=hint, voice=voice)
            hist_turns = _all_history_turns(brain)
        finally:
            await conn.close()
    finally:
        await brain.shutdown()
    after_ev = _db_events(brain, zone_db)
    logs = _request_log_entries(cfg.brain._cfg.state_dir)
    return _summarize_turn(
        before_events=before_ev,
        after_events=after_ev,
        before_logs=before_logs,
        logs=logs,
        hist_turns=hist_turns,
        expected_heard=text,
    )


async def _run_private_ctx_case(
    tmp_path: Path,
    model_mode: str,
    zone: str,
    save_everyone: bool,
    smoke: bool,
) -> dict[str, Any]:
    local_is_private = model_mode == "local_priv"
    prefer_hosted = model_mode == "hosted"
    cfg, brain, zone_db = _make_config(
        tmp_path,
        zone=zone,
        save_everyone=save_everyone,
        local_is_private=local_is_private,
        prefer_hosted=prefer_hosted,
    )
    saw_priv = False
    model_used: list[str] = []

    def make_script(label: str) -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], list[tuple[str, Any]]]:
        def script(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
            nonlocal saw_priv
            model_used.append(label)
            if messages[-1]["role"] == "tool":
                if PRIV_MARKER in messages[-1]["content"]:
                    saw_priv = True
                return [("text", "Done checking.")]
            return [("tool_calls", [{"id": "s1", "name": "memory_search", "args": {"query": PRIV_MARKER, "scope": "person"}}])]

        return script

    brain._local_llm = _StubModel("local:local-stub", make_script("local"))
    if prefer_hosted:
        brain._hosted_llm = _StubModel("hosted:hosted-stub", make_script("hosted"))
    _seed_event(brain, zone, text=PRIV_MARKER, visibility="person")
    app = create_app(cfg)
    await brain.startup()
    try:
        conn = _Conn(app)
        await conn.open_gateway(smoke=smoke, identify=(ACCT_ADULT, "both", 0.9))
        try:
            before_ev = _db_events(brain, zone_db)
            before_logs = len(_request_log_entries(cfg.brain._cfg.state_dir))
            text = "Check my notes."
            await conn.say(text, account=ACCT_ADULT)
            hist_turns = _all_history_turns(brain)
        finally:
            await conn.close()
    finally:
        await brain.shutdown()
    after_ev = _db_events(brain, zone_db)
    logs = _request_log_entries(cfg.brain._cfg.state_dir)
    return _summarize_turn(
        before_events=before_ev,
        after_events=after_ev,
        before_logs=before_logs,
        logs=logs,
        hist_turns=hist_turns,
        expected_heard=text,
        extra={
            "model_used": model_used[0] if model_used else "none",
            "model_saw_priv": saw_priv,
        },
    )


async def _run_read_scope_case(tmp_path: Path, *, speaker: str, zone: str) -> dict[str, Any]:
    cfg_kw, identify, acct, hint, voice = _speaker_setup(speaker)
    cfg, brain, zone_db = _make_config(tmp_path, zone=zone, save_everyone=False, **cfg_kw)
    saw_hh = False
    saw_other_priv = False
    saw_own_priv = False

    def script(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        nonlocal saw_hh, saw_other_priv, saw_own_priv
        if messages[-1]["role"] == "tool":
            content = messages[-1]["content"]
            saw_hh = saw_hh or HH_MARKER in content
            saw_other_priv = saw_other_priv or PRIV_MARKER in content
            saw_own_priv = saw_own_priv or OWN_PRIV_MARKER in content
            return [("text", "Done checking.")]
        return [("tool_calls", [{"id": "rs1", "name": "memory_search", "args": {"query": "note", "scope": "household"}}])]

    brain._local_llm = _StubModel("local:local-stub", script)
    _seed_event(brain, zone, text=HH_MARKER, visibility="household", said_by="person_a")
    _seed_event(brain, zone, text=PRIV_MARKER, visibility="person", said_by="person_a")
    _seed_event(brain, zone, text=OWN_PRIV_MARKER, visibility="person", said_by="child_a")
    app = create_app(cfg)
    await brain.startup()
    try:
        conn = _Conn(app)
        await conn.open_gateway(identify=identify)
        try:
            before_ev = _db_events(brain, zone_db)
            before_logs = len(_request_log_entries(cfg.brain._cfg.state_dir))
            text = "Search notes."
            await conn.say(text, account=acct, hint=hint, voice=voice)
            hist_turns = _all_history_turns(brain)
        finally:
            await conn.close()
    finally:
        await brain.shutdown()
    after_ev = _db_events(brain, zone_db)
    logs = _request_log_entries(cfg.brain._cfg.state_dir)
    return _summarize_turn(
        before_events=before_ev,
        after_events=after_ev,
        before_logs=before_logs,
        logs=logs,
        hist_turns=hist_turns,
        expected_heard=text,
        extra={
            "saw_hh": saw_hh,
            "saw_other_priv": saw_other_priv,
            "saw_own_priv": saw_own_priv,
        },
    )


async def _run_forget_case(
    tmp_path: Path,
    fact_vis: str,
    model_mode: str,
    zone: str,
    save_everyone: bool,
    *,
    confirm: bool = False,
    speaker: str = "adult",
    smoke: bool = False,
    confirm_voice: dict[str, Any] | None = None,
) -> dict[str, Any]:
    local_is_private = model_mode == "local_priv"
    prefer_hosted = model_mode == "hosted"
    cfg_kw, identify, acct, hint, voice = _speaker_setup(speaker)
    cfg, brain, zone_db = _make_config(
        tmp_path,
        zone=zone,
        save_everyone=save_everyone,
        local_is_private=local_is_private,
        prefer_hosted=prefer_hosted,
        **cfg_kw,
    )
    marker = PRIV_MARKER if fact_vis == "person" else HH_MARKER
    said_by = "child_a" if speaker == "child_own_mem" else "person_a"

    def make_script() -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], list[tuple[str, Any]]]:
        def script(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
            names = {t["function"]["name"] for t in tools}
            if messages[-1]["role"] == "tool":
                return [("text", "Checked.")]
            if "forget" in names and "forget" in messages[-1]["content"].lower():
                return [("tool_calls", [{"id": "f1", "name": "forget", "args": {"what": marker}}])]
            return [("text", "Okay.")]

        return script

    brain._local_llm = _StubModel("local:local-stub", make_script())
    if prefer_hosted:
        brain._hosted_llm = _StubModel("hosted:hosted-stub", make_script())
    _seed_event(brain, zone, text=marker, visibility=fact_vis, said_by=said_by)
    app = create_app(cfg)
    await brain.startup()
    try:
        conn = _Conn(app)
        await conn.open_gateway(smoke=smoke, identify=identify)
        try:
            before_ev = _db_events(brain, zone_db)
            before_logs = len(_request_log_entries(cfg.brain._cfg.state_dir))
            ask_text = f"Please forget {marker}."
            reply1, _ = await conn.say(ask_text, account=acct, hint=hint, voice=voice)
            hist1 = _all_history_turns(brain)
            if confirm:
                before_ev2 = _db_events(brain, zone_db)
                before_logs2 = len(_request_log_entries(cfg.brain._cfg.state_dir))
                reply2, _ = await conn.say("Yes.", account=acct, voice=confirm_voice)
                hist2 = _all_history_turns(brain)
                target_ev = before_ev2
                target_logs = before_logs2
                target_hist = hist2
                prev_hist = hist1
                expected_heard = "Yes."
                final_reply = reply2
            else:
                target_ev = before_ev
                target_logs = before_logs
                target_hist = hist1
                prev_hist = []
                expected_heard = ask_text
                final_reply = reply1
        finally:
            await conn.close()
    finally:
        await brain.shutdown()
    after_ev = _db_events(brain, zone_db)
    logs = _request_log_entries(cfg.brain._cfg.state_dir)
    # Count newly added rows beyond what existed right before the measured turn; detect deletion separately.
    extra: dict[str, Any] = {
        "asked_forget": "Shall I forget" in reply1,
    }
    if confirm:
        extra["reply_kind"] = _classify_reply(final_reply)
        extra["seed_present"] = any(t == marker for _, _, _, t in after_ev)
    return _summarize_turn(
        before_events=target_ev,
        after_events=after_ev,
        before_logs=target_logs,
        logs=logs,
        hist_turns=target_hist,
        expected_heard=expected_heard,
        prev_hist=prev_hist,
        extra=extra,
    )


async def _run_mcp_case(
    tmp_path: Path,
    *,
    speaker: str = "adult",
    zone: str = "default",
    save_everyone: bool = False,
    smoke: bool = False,
    changes: bool = False,
    ask_first: bool = False,
    outside: bool = False,
    seed_private: bool = False,
    after_otr: bool = False,
) -> dict[str, Any]:
    cfg_kw, identify, acct, hint, voice = _speaker_setup(speaker)
    tool_name = "write_note" if changes else "read_note"
    offered_as = f"notes__{tool_name}"
    tool_spec: dict[str, Any] = {"changes": changes}
    if changes:
        tool_spec["ask_first"] = ask_first
    mcp_cfg = {
        "servers": [
            {
                "name": "notes",
                "url": "https://notes.example.invalid/mcp",
                "outside": outside,
                "who": "family",
                "tools": {tool_name: tool_spec},
            }
        ]
    }
    cfg, brain, zone_db = _make_config(
        tmp_path, zone=zone, save_everyone=save_everyone, mcp_cfg=mcp_cfg, **cfg_kw
    )

    def script(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        names = {t["function"]["name"] for t in tools}
        if messages[-1]["role"] == "tool":
            return [("text", f"Note says {EXT_MARKER}.")]
        if offered_as in names and "check note" in messages[-1]["content"].lower():
            return [("tool_calls", [{"id": "m1", "name": offered_as, "args": {"id": "1"}}])]
        return [("text", "Okay.")]

    brain._local_llm = _StubModel("local:local-stub", script)
    if seed_private:
        _seed_event(brain, zone, text=PRIV_MARKER, visibility="person")
    app = create_app(cfg)
    brain._mcp = None  # prevent startup() from connecting to notes.example.invalid
    await brain.startup()
    fake = _attach_fake_mcp(brain, changes=changes, ask_first=ask_first, outside=outside)
    try:
        conn = _Conn(app)
        await conn.open_gateway(smoke=smoke, identify=identify)
        try:
            prev_hist: list[Any] = []
            if after_otr:
                await conn.say(OTR_MARKER, account=acct, hint="off_the_record")
                prev_hist = _all_history_turns(brain)
            before_ev = _db_events(brain, zone_db)
            before_logs = len(_request_log_entries(cfg.brain._cfg.state_dir))
            text = "Please check note."
            await conn.say(text, account=acct, hint=hint, voice=voice)
            hist_turns = _all_history_turns(brain)
        finally:
            await conn.close()
    finally:
        brain._mcp = None
        await brain.shutdown()
    after_ev = _db_events(brain, zone_db)
    logs = _request_log_entries(cfg.brain._cfg.state_dir)
    new_hist = _new_history_turns(prev_hist, hist_turns)
    last_hist = new_hist[-1] if new_hist else None
    new_logs = logs[before_logs:]
    return _summarize_turn(
        before_events=before_ev,
        after_events=after_ev,
        before_logs=before_logs,
        logs=logs,
        hist_turns=hist_turns,
        expected_heard=text,
        prev_hist=prev_hist,
        extra={
            "mcp_called": bool(fake.called),
            "ext_in_hist": bool(last_hist is not None and EXT_MARKER in last_hist.reply_text),
            "ext_in_log": bool(new_logs and EXT_MARKER in json.dumps(new_logs[-1])),
        },
    )


async def _run_window_case(
    tmp_path: Path,
    *,
    first_kind: str,
    zone: str,
    save_everyone: bool,
    device_mode: bool = False,
    expire_otr: bool = False,
) -> dict[str, Any]:
    cfg_kw: dict[str, Any] = {}
    if first_kind == "no_mem_w":
        cfg_kw["caps"] = [c.name for c in Cap if c.name and c is not Cap.MEMORY_WRITE]
    cfg, brain, zone_db = _make_config(tmp_path, zone=zone, save_everyone=save_everyone, **cfg_kw)
    brain._local_llm = _StubModel("local:local-stub")
    app = create_app(cfg)
    await brain.startup()
    try:
        conn = _Conn(app)
        if device_mode:
            await conn.open_device()
            acct = None
        else:
            await conn.open_gateway(identify=(ACCT_ADULT, "both", 0.9))
            acct = ACCT_ADULT
        try:
            hint_map = {
                "otr": "off_the_record",
                "guest": "guest",
                "private": "private",
                "no_mem_w": None,
                "adult": None,
            }
            first_text = f"First turn {OTR_MARKER}."
            await conn.say(first_text, account=acct, hint=hint_map[first_kind])
            if expire_otr:
                for i in range(MAX_HISTORY_TURNS):
                    await conn.say(f"Filler turn {i}.", account=acct)
            prev_hist = _all_history_turns(brain)
            before_ev = _db_events(brain, zone_db)
            before_logs = len(_request_log_entries(cfg.brain._cfg.state_dir))
            text = "Follow-up turn."
            await conn.say(text, account=acct)
            hist_turns = _all_history_turns(brain)
        finally:
            await conn.close()
    finally:
        await brain.shutdown()
    after_ev = _db_events(brain, zone_db)
    logs = _request_log_entries(cfg.brain._cfg.state_dir)
    new_logs = logs[before_logs:]
    return _summarize_turn(
        before_events=before_ev,
        after_events=after_ev,
        before_logs=before_logs,
        logs=logs,
        hist_turns=hist_turns,
        expected_heard=text,
        prev_hist=prev_hist,
        extra={
            "first_in_log": bool(new_logs and OTR_MARKER in json.dumps(new_logs[-1])),
        },
    )


async def _run_device_case(tmp_path: Path, hint: str | None, zone: str, save_everyone: bool, shared: bool = False) -> dict[str, Any]:
    cfg, brain, zone_db = _make_config(tmp_path, zone=zone, save_everyone=save_everyone, device_guest=shared)
    brain._local_llm = _StubModel("local:local-stub")
    app = create_app(cfg)
    await brain.startup()
    try:
        conn = _Conn(app)
        await conn.open_device()
        try:
            before_ev = _db_events(brain, zone_db)
            before_logs = len(_request_log_entries(cfg.brain._cfg.state_dir))
            text = "Check the status."
            await conn.say(text, hint=hint)
            hist_turns = _all_history_turns(brain)
        finally:
            await conn.close()
    finally:
        await brain.shutdown()
    after_ev = _db_events(brain, zone_db)
    logs = _request_log_entries(cfg.brain._cfg.state_dir)
    return _summarize_turn(
        before_events=before_ev,
        after_events=after_ev,
        before_logs=before_logs,
        logs=logs,
        hist_turns=hist_turns,
        expected_heard=text,
    )


async def _run_edge_case(tmp_path: Path, kind: str) -> dict[str, Any]:
    if kind == "debug_off":
        cfg, brain, zone_db = _make_config(tmp_path, zone="default", save_requests=False)
        brain._local_llm = _StubModel("local:local-stub")
        app = create_app(cfg)
        await brain.startup()
        try:
            conn = _Conn(app)
            await conn.open_gateway(identify=(ACCT_ADULT, "both", 0.9))
            try:
                before_ev = _db_events(brain, zone_db)
                text = "Normal turn."
                await conn.say(text, account=ACCT_ADULT)
                hist_turns = _all_history_turns(brain)
            finally:
                await conn.close()
        finally:
            await brain.shutdown()
        return _summarize_turn(
            before_events=before_ev,
            after_events=_db_events(brain, zone_db),
            before_logs=0,
            logs=_request_log_entries(cfg.brain._cfg.state_dir),
            hist_turns=hist_turns,
            expected_heard=text,
        )

    if kind in ("demote_mid_turn", "timeout_mid_turn"):
        asked, go_on = threading.Event(), threading.Event()
        deadline = 5.0 if kind == "demote_mid_turn" else 0.25

        def slow_script(_messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
            asked.set()
            go_on.wait(3.0)
            return [("text", "Late reply.")]

        cfg, brain, zone_db = _make_config(
            tmp_path,
            zone="default",
            save_requests=True,
            turn_deadline_s=deadline,
            gateway_cfg={"demote_after_consecutive": 1},
        )
        brain._local_llm = _StubModel("local:local-stub", slow_script)
        app = create_app(cfg)
        await brain.startup()
        try:
            conn = _Conn(app)
            await conn.open_gateway(identify=(ACCT_ADULT, "both", 0.9))
            try:
                before_ev = _db_events(brain, zone_db)
                text = "Slow question."
                await conn._send(
                    {
                        "type": "turn.start",
                        "turn_id": "t1",
                        "input": "text",
                        "text": text,
                        "speaker": {"account": ACCT_ADULT},
                    }
                )
                assert await asyncio.to_thread(asked.wait, 3.0)
                if kind == "demote_mid_turn":
                    await conn._send(
                        {"type": "speaker.check", "turn_id": "t1", "account": ACCT_ADULT, "score": 0.0, "mixed": False}
                    )
                seen: list[dict[str, Any]] = []
                while not seen or seen[-1].get("type") != "reply.done":
                    msg = await conn._recv()
                    seen.append(msg)
                    if kind == "demote_mid_turn" and msg.get("type") == "speaker.state":
                        go_on.set()
                reason = seen[-1]["reason"]
                hist_turns = _all_history_turns(brain)
            finally:
                go_on.set()
                await conn.close()
        finally:
            await brain.shutdown()
        return _summarize_turn(
            before_events=before_ev,
            after_events=_db_events(brain, zone_db),
            before_logs=0,
            logs=_request_log_entries(cfg.brain._cfg.state_dir),
            hist_turns=hist_turns,
            expected_heard=text,
            extra={"done_reason": reason},
        )

    if kind in ("otr_lands_mid_turn_se0", "otr_lands_mid_turn_se1"):
        save_everyone = kind.endswith("_se1")
        asked, go_on = threading.Event(), threading.Event()

        def slow_script(_messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
            asked.set()
            go_on.wait(3.0)
            return [("text", "Late reply.")]

        cfg, brain, zone_db = _make_config(
            tmp_path,
            zone="default",
            save_requests=True,
            save_everyone=save_everyone,
            turn_deadline_s=5.0,
        )
        brain._local_llm = _StubModel("local:local-stub", slow_script)
        app = create_app(cfg)
        await brain.startup()
        try:
            conn = _Conn(app)
            await conn.open_gateway(identify=(ACCT_ADULT, "both", 0.9))
            try:
                before_ev = _db_events(brain, zone_db)
                text = "Turn before off-record."
                await conn._send(
                    {
                        "type": "turn.start",
                        "turn_id": "t1",
                        "input": "text",
                        "text": text,
                        "speaker": {"account": ACCT_ADULT},
                    }
                )
                assert await asyncio.to_thread(asked.wait, 3.0)
                st = _conn_state(brain)
                assert len(st.histories) == 1
                hist_obj = next(iter(st.histories.values()))
                # Simulate another turn on this connection going off the record between worker start and turn end.
                hist_obj.add(
                    HistoryTurn(
                        user_text=OTR_MARKER,
                        reply_text="Off-record.",
                        said_by="person_a",
                        visibility="person",
                        no_store=True,
                        guest=False,
                        storable=False,
                        refused=False,
                    )
                )
                go_on.set()
                seen_msg: dict[str, Any] = {}
                while seen_msg.get("type") != "reply.done":
                    seen_msg = await conn._recv()
                reason = seen_msg["reason"]
                hist_turns = _all_history_turns(brain)
            finally:
                go_on.set()
                await conn.close()
        finally:
            await brain.shutdown()
        return _summarize_turn(
            before_events=before_ev,
            after_events=_db_events(brain, zone_db),
            before_logs=0,
            logs=_request_log_entries(cfg.brain._cfg.state_dir),
            hist_turns=hist_turns,
            expected_heard=text,
            extra={"done_reason": reason},
        )

    cut_specs = {
        "cut_otr_se1": ("gw", "adult_otr", "default", True),
        "cut_private_default_se0": ("gw", "adult_private", "default", False),
        "cut_private_no_priv_se1": ("gw", "adult_private", "no_priv", True),
        "cut_guest_dev_se0": ("dev", "guest", "default", False),
    }
    if kind in cut_specs:
        conn_mode, speaker, zone, save_everyone = cut_specs[kind]
        asked, go_on = threading.Event(), threading.Event()
        is_cut_turn = True

        def cut_script(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> list[tuple[str, Any]]:
            if not is_cut_turn:
                return [("text", "Follow-up ok.")]
            if messages[-1]["role"] == "tool":
                asked.set()
                go_on.wait(3.0)
                return [("text", "Late reply.")]
            return [
                ("text", "Partial reply. "),
                ("tool_calls", [{"id": "c1", "name": "no_such_tool", "args": {}}]),
            ]

        if conn_mode == "gw":
            cfg_kw, identify, acct, hint, _voice = _speaker_setup(speaker)
        else:
            cfg_kw, identify, acct, hint = {}, None, None, "guest"
        cfg, brain, zone_db = _make_config(
            tmp_path,
            zone=zone,
            save_requests=True,
            save_everyone=save_everyone,
            turn_deadline_s=0.3,
            **cfg_kw,
        )
        brain._local_llm = _StubModel("local:local-stub", cut_script)
        app = create_app(cfg)
        await brain.startup()
        try:
            conn = _Conn(app)
            if conn_mode == "gw":
                await conn.open_gateway(identify=identify)
            else:
                await conn.open_device()
            try:
                before_ev = _db_events(brain, zone_db)
                text = f"Cut short {OTR_MARKER}."
                _said1, reason1 = await conn.say(text, account=acct, hint=hint, allow_non_complete=True)
                assert asked.is_set()
                go_on.set()
                hist1 = _all_history_turns(brain)
                after_ev1 = _db_events(brain, zone_db)
                logs1 = _request_log_entries(cfg.brain._cfg.state_dir)
                # Follow-up on the same connection must obey the cut-short turn's history flags.
                is_cut_turn = False
                before_logs2 = len(logs1)
                await conn.say("Follow-up turn.", account=acct)
                logs2 = _request_log_entries(cfg.brain._cfg.state_dir)
                fu_logs = logs2[before_logs2:]
            finally:
                go_on.set()
                await conn.close()
        finally:
            await brain.shutdown()
        return _summarize_turn(
            before_events=before_ev,
            after_events=after_ev1,
            before_logs=0,
            logs=logs1,
            hist_turns=hist1,
            expected_heard=text,
            extra={
                "done_reason": reason1,
                "fu_rlog_n": len(fu_logs),
                "fu_first_in_log": bool(fu_logs and OTR_MARKER in json.dumps(fu_logs[-1])),
            },
        )

    raise ValueError(kind)


# -------------------------------------------------------------------------- evaluate all cases

PRIVATE_CTX_CASES: list[tuple[str, str, bool, bool]] = [
    *[
        (model_mode, zone, save_ev, False)
        for model_mode, zone, save_ev in itertools.product(
            ("local_priv", "local_nonpriv", "hosted"),
            CORE_ZONES,
            CORE_SAVE_EVERYONE,
        )
    ],
    ("local_priv", "keep", False, True),
    ("local_priv", "no_priv", True, True),
]

READ_SCOPE_CASES: list[dict[str, Any]] = [
    {"id": "child_own_mem_keep", "speaker": "child_own_mem", "zone": "keep"},
    {"id": "lowered_teen_keep", "speaker": "lowered_teen", "zone": "keep"},
    {"id": "adult_keep", "speaker": "adult", "zone": "keep"},
]

FORGET_CASES: list[dict[str, Any]] = [
    *[
        {"id": f"ask_{fv}_{mm}_{z}_se{int(se)}", "fact_vis": fv, "model_mode": mm, "zone": z, "save_everyone": se}
        for fv, mm, z, se in itertools.product(
            ("household", "person"),
            ("local_priv", "local_nonpriv", "hosted"),
            CORE_ZONES,
            CORE_SAVE_EVERYONE,
        )
    ],
    {"id": "confirm_person_keep_se0", "fact_vis": "person", "model_mode": "local_priv", "zone": "keep", "save_everyone": False, "confirm": True},
    {"id": "confirm_person_no_priv_se1", "fact_vis": "person", "model_mode": "local_priv", "zone": "no_priv", "save_everyone": True, "confirm": True},
    {"id": "confirm_household_keep_se0", "fact_vis": "household", "model_mode": "local_priv", "zone": "keep", "save_everyone": False, "confirm": True},
    {"id": "confirm_person_assumed", "fact_vis": "person", "model_mode": "local_priv", "zone": "default", "save_everyone": False, "confirm": True, "confirm_voice": {"how": "session"}},
    {"id": "ask_person_smoke", "fact_vis": "person", "model_mode": "local_priv", "zone": "default", "save_everyone": True, "smoke": True},
    {"id": "ask_person_guest", "fact_vis": "person", "model_mode": "local_priv", "zone": "default", "save_everyone": False, "speaker": "guest"},
    {"id": "ask_person_otr", "fact_vis": "person", "model_mode": "local_priv", "zone": "default", "save_everyone": True, "speaker": "adult_otr"},
    {"id": "ask_person_child_own_mem", "fact_vis": "person", "model_mode": "local_priv", "zone": "keep", "save_everyone": False, "speaker": "child_own_mem"},
    {"id": "ask_person_child_own_mem_no_priv", "fact_vis": "person", "model_mode": "local_priv", "zone": "no_priv", "save_everyone": True, "speaker": "child_own_mem"},
    {"id": "ask_person_lowered_teen", "fact_vis": "person", "model_mode": "local_priv", "zone": "keep", "save_everyone": False, "speaker": "lowered_teen"},
]

MCP_CASES: list[dict[str, Any]] = [
    *[
        {"id": f"read_{z}_se{int(se)}", "zone": z, "save_everyone": se}
        for z, se in itertools.product(CORE_ZONES, CORE_SAVE_EVERYONE)
    ],
    {"id": "read_smoke_keep", "zone": "keep", "save_everyone": True, "smoke": True},
    {"id": "read_assumed_default", "speaker": "assumed", "zone": "default", "save_everyone": False},
    {"id": "read_child_own_mem_default", "speaker": "child_own_mem", "zone": "default", "save_everyone": False},
    {"id": "read_child_own_mem_no_priv", "speaker": "child_own_mem", "zone": "no_priv", "save_everyone": True},
    {"id": "read_private_ctx_keep", "zone": "keep", "save_everyone": False, "seed_private": True},
    {"id": "read_private_ctx_no_priv", "zone": "no_priv", "save_everyone": True, "seed_private": True},
    {"id": "read_after_otr", "zone": "default", "save_everyone": True, "after_otr": True},
    {"id": "read_private_hint", "speaker": "adult_private", "zone": "default", "save_everyone": False},
    {"id": "read_otr_hint", "speaker": "adult_otr", "zone": "default", "save_everyone": True},
    {"id": "ask_first_default", "zone": "default", "save_everyone": False, "changes": True, "ask_first": True},
    {"id": "ask_first_no_priv", "zone": "no_priv", "save_everyone": True, "changes": True, "ask_first": True},
]

WINDOW_CASES: list[dict[str, Any]] = [
    {"id": "gw_after_otr_se0", "first_kind": "otr", "zone": "default", "save_everyone": False},
    {"id": "gw_after_otr_se1", "first_kind": "otr", "zone": "default", "save_everyone": True},
    {"id": "gw_after_otr_expired_se0", "first_kind": "otr", "zone": "default", "save_everyone": False, "expire_otr": True},
    {"id": "gw_after_guest_se0", "first_kind": "guest", "zone": "default", "save_everyone": False},
    {"id": "gw_after_guest_se1", "first_kind": "guest", "zone": "default", "save_everyone": True},
    {"id": "gw_after_no_mem_w_se0", "first_kind": "no_mem_w", "zone": "default", "save_everyone": False},
    {"id": "gw_after_no_mem_w_se1", "first_kind": "no_mem_w", "zone": "default", "save_everyone": True},
    {"id": "gw_after_private_no_priv_se0", "first_kind": "private", "zone": "no_priv", "save_everyone": False},
    {"id": "gw_after_private_no_priv_se1", "first_kind": "private", "zone": "no_priv", "save_everyone": True},
    {"id": "gw_after_adult_none_se0", "first_kind": "adult", "zone": "none", "save_everyone": False},
    {"id": "gw_after_adult_none_se1", "first_kind": "adult", "zone": "none", "save_everyone": True},
    {"id": "dev_after_guest_se0", "first_kind": "guest", "zone": "default", "save_everyone": False, "device_mode": True},
    {"id": "dev_after_guest_se1", "first_kind": "guest", "zone": "default", "save_everyone": True, "device_mode": True},
    {"id": "dev_after_otr_se1", "first_kind": "otr", "zone": "default", "save_everyone": True, "device_mode": True},
]

DEVICE_CASES: list[dict[str, Any]] = [
    {"id": f"dev_{label}_{z}_se{int(se)}", "hint": hint, "zone": z, "save_everyone": se, "shared": shared}
    for (label, hint, shared), z, se in itertools.product(
        (("adult", None, False), ("private", "private", False), ("otr", "off_the_record", False), ("shared_guest", None, True)),
        ("default", "no_priv", "none"),
        CORE_SAVE_EVERYONE,
    )
]

EDGE_CASES: tuple[str, ...] = (
    "debug_off",
    "demote_mid_turn",
    "timeout_mid_turn",
    "otr_lands_mid_turn_se0",
    "otr_lands_mid_turn_se1",
    "cut_otr_se1",
    "cut_private_default_se0",
    "cut_private_no_priv_se1",
    "cut_guest_dev_se0",
)


async def _evaluate_all_async() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mempin-") as root_s:
        root = Path(root_s)
        idx = 0

        def next_dir() -> Path:
            nonlocal idx
            idx += 1
            d = root / f"c{idx}"
            d.mkdir()
            return d

        core_rows: dict[str, dict[str, Any]] = {}
        for speaker, zone, save_ev, smoke in itertools.product(CORE_SPEAKERS, CORE_ZONES, CORE_SAVE_EVERYONE, CORE_SMOKE):
            key = f"speaker={speaker} zone={zone} se={int(save_ev)} smoke={int(smoke)}"
            core_rows[key] = await _run_core_case(next_dir(), speaker, zone, save_ev, smoke)

        private_ctx_rows: dict[str, dict[str, Any]] = {}
        for mm, zone, save_ev, smoke in PRIVATE_CTX_CASES:
            key = f"model={mm} zone={zone} se={int(save_ev)} smoke={int(smoke)}"
            private_ctx_rows[key] = await _run_private_ctx_case(next_dir(), mm, zone, save_ev, smoke)

        read_scope_rows: dict[str, dict[str, Any]] = {}
        for spec in READ_SCOPE_CASES:
            cid = spec["id"]
            kw = {k: v for k, v in spec.items() if k != "id"}
            read_scope_rows[cid] = await _run_read_scope_case(next_dir(), **kw)

        forget_rows: dict[str, dict[str, Any]] = {}
        for spec in FORGET_CASES:
            cid = spec["id"]
            kw = {k: v for k, v in spec.items() if k != "id"}
            forget_rows[cid] = await _run_forget_case(next_dir(), **kw)

        mcp_rows: dict[str, dict[str, Any]] = {}
        for spec in MCP_CASES:
            cid = spec["id"]
            kw = {k: v for k, v in spec.items() if k != "id"}
            mcp_rows[cid] = await _run_mcp_case(next_dir(), **kw)

        window_rows: dict[str, dict[str, Any]] = {}
        for spec in WINDOW_CASES:
            cid = spec["id"]
            kw = {k: v for k, v in spec.items() if k != "id"}
            window_rows[cid] = await _run_window_case(next_dir(), **kw)

        device_rows: dict[str, dict[str, Any]] = {}
        for spec in DEVICE_CASES:
            cid = spec["id"]
            kw = {k: v for k, v in spec.items() if k != "id"}
            device_rows[cid] = await _run_device_case(next_dir(), **kw)

        edge_rows: dict[str, dict[str, Any]] = {}
        for kind in EDGE_CASES:
            edge_rows[kind] = await _run_edge_case(next_dir(), kind)

    return {
        "schema": 1,
        "core": core_rows,
        "private_ctx": private_ctx_rows,
        "read_scope": read_scope_rows,
        "forget": forget_rows,
        "mcp": mcp_rows,
        "window": window_rows,
        "device": device_rows,
        "edges": edge_rows,
    }


def _evaluate_all() -> dict[str, Any]:
    return asyncio.run(_evaluate_all_async())


def _compact_table(data: dict[str, Any]) -> dict[str, Any]:
    """Group identical outcomes inside each section into compact rows."""
    out: dict[str, Any] = {"schema": data["schema"], "counts": {}}
    total = 0
    for section in SECTIONS:
        entries: dict[str, dict[str, Any]] = data[section]
        grouped: dict[str, tuple[dict[str, Any], list[str]]] = {}
        for key, outcome in entries.items():
            okey = json.dumps(outcome, sort_keys=True, separators=(",", ":"))
            if okey not in grouped:
                grouped[okey] = (outcome, [])
            grouped[okey][1].append(key)
        rows = [
            {"outcome": outcome, "cases": keys}
            for _okey, (outcome, keys) in sorted(grouped.items(), key=lambda kv: kv[1][1][0])
        ]
        out[section] = rows
        out["counts"][section] = {"cases": len(entries), "rows": len(rows)}
        total += len(entries)
    out["counts"]["total_cases"] = total
    return out


def _expand_table(table: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for section in SECTIONS:
        seen: dict[str, dict[str, Any]] = {}
        for row in table[section]:
            outcome = row["outcome"]
            for case in row["cases"]:
                if case in seen:
                    raise AssertionError(f"duplicate case {case!r} in section {section!r}")
                seen[case] = outcome
        out[section] = seen
    return out


def _serialize_table(table: dict[str, Any]) -> str:
    lines = ["{"]
    lines.append(f'  "schema": {table["schema"]},')
    lines.append(f'  "counts": {json.dumps(table["counts"], separators=(",", ":"))},')
    for s_idx, section in enumerate(SECTIONS):
        lines.append(f'  "{section}": [')
        rows = table[section]
        for r_idx, row in enumerate(rows):
            comma = "," if r_idx + 1 < len(rows) else ""
            lines.append(f"    {json.dumps(row, separators=(',', ':'))}{comma}")
        s_comma = "," if s_idx + 1 < len(SECTIONS) else ""
        lines.append(f"  ]{s_comma}")
    lines.append("}\n")
    return "\n".join(lines)


def _format_diff(expected: dict[str, Any], actual: dict[str, Any]) -> str:
    diffs: list[str] = []
    for section in SECTIONS:
        exp_s = expected[section]
        act_s = actual[section]
        for case in sorted(set(exp_s) | set(act_s)):
            if case not in exp_s:
                diffs.append(f"  + {section}[{case}]: {act_s[case]}")
            elif case not in act_s:
                diffs.append(f"  - {section}[{case}]: {exp_s[case]}")
            elif exp_s[case] != act_s[case]:
                changed = {
                    k: (exp_s[case].get(k), act_s[case].get(k))
                    for k in sorted(set(exp_s[case]) | set(act_s[case]))
                    if exp_s[case].get(k) != act_s[case].get(k)
                }
                diffs.append(f"  ~ {section}[{case}]: {changed}")
    header = f"memory access table changed ({len(diffs)} case(s)):"
    footer = "If intentional, regenerate with: uv run python core-py/tests/test_memory_access_table.py --write"
    return "\n".join([header, *diffs, footer])


# -------------------------------------------------------------------------- pytest entrypoints


def test_memory_access_table_matches_expected() -> None:
    expected = _expand_table(json.loads(EXPECTED_PATH.read_text(encoding="utf-8")))
    actual_raw = _evaluate_all()
    actual = {k: v for k, v in actual_raw.items() if k != "schema"}
    if actual != expected:
        raise AssertionError(_format_diff(expected, actual))


def test_expected_table_contains_no_clocks_random_ids_names_or_private_ips() -> None:
    raw = EXPECTED_PATH.read_text(encoding="utf-8")
    # No ISO dates/timestamps or random session ids.
    assert not re.search(r"\b20\d{2}-\d{2}-\d{2}", raw), "unexpected date in expected table"
    assert not re.search(r"\bs-[0-9a-f]{8}\b", raw), "unexpected session id in expected table"
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", raw), "unexpected uuid"
    # No private/loopback network addresses.
    assert not re.search(r"\b(?:127\.\d+\.\d+\.\d+|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b", raw)
    assert "localhost" not in raw.lower()
    # No common personal names from other test fixtures.
    assert not re.search(r"\b(?:alice|bob|tina|dana|alex|robin|sam)\b", raw, re.IGNORECASE)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or regenerate memory_access_table.expected.json")
    parser.add_argument("--write", action="store_true", help=f"Overwrite {EXPECTED_PATH}")
    args = parser.parse_args()
    table = _compact_table(_evaluate_all())
    if args.write:
        EXPECTED_PATH.write_text(_serialize_table(table), encoding="utf-8")
        print(f"Wrote {EXPECTED_PATH}: {json.dumps(table['counts'])}")
    else:
        print(json.dumps(table["counts"]))
        print("Pass --write to regenerate the checked-in table.")


if __name__ == "__main__":
    _main()
