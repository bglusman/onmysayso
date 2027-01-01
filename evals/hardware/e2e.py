"""Real-core dry-run end-to-end hardware benchmark stage.

Runs fixed synthetic household utterances through the real ``core-py/household.brain.HouseholdBrain`` with
``ha.dry_run = true`` and an in-memory fake ``HaClient`` (loopback and caller-named model servers only; all
other egress is stubbed and refused by an in-process socket/DNS guard).

Usage:
  env -u OPENCODE_API_KEY -u OPENCODE_GO_API_KEY \\
    uv run python -m evals.hardware.e2e \\
      --chat-url http://127.0.0.1:18090/v1 --chat-model Qwen3.5-0.8B-Q8_0 \\
      [--decision-url http://127.0.0.1:18090/v1 --decision-model Qwen3.5-0.8B-Q8_0]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import hashlib
import ipaddress
import json
import logging
import math
import os
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
CORE_PY = ROOT / "core-py"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from onmysayso_bench.eval_score import median, percentile  # noqa: E402
from onmysayso_client.settings import on_house_network  # noqa: E402
from onmysayso_tools import tools as core_tools  # noqa: E402
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES  # noqa: E402
from onmysayso_tools.ha import OFFICE_LIGHT, OFFICE_LIGHTS, Device as HaDevice, HaClient  # noqa: E402
from onmysayso_tools.home import HomeTool  # noqa: E402
from web_client.devices import make_device  # noqa: E402

from household.brain import HouseholdBrain  # noqa: E402
from household.config import DEFAULT_PLACE, parse_config  # noqa: E402
from household.skill_spec import SkillRegistry  # noqa: E402

E2E_CASE_SET_VERSION = "e2e-household-v1"
MIN_P95_SAMPLES = 20
BENCH_TOKEN = "e2e-bench-fake-token-000000000000"
BENCH_DEVICE_ID = "bench-device"
BENCH_USER = "Adult"
BENCH_ROOM = "kitchen"

_KEEP_ENV_EXACT: frozenset[str] = frozenset({
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE",
    "VIRTUAL_ENV", "SSL_CERT_FILE", "SSL_CERT_DIR", "SYSTEMROOT", "TZ", "TERM",
    "USER", "LOGNAME",
})
_KEEP_ENV_PREFIXES: tuple[str, ...] = ("PYTHON",)
_BLOCKED_ENV_PREFIXES: tuple[str, ...] = (
    "ONMYSAYSO_", "OPENCODE_", "OPENAI_", "ANTHROPIC_", "GEMINI_", "GOOGLE_",
    "OPENROUTER_", "BRAVE_", "SPOTIFY_", "HOME_ASSISTANT_", "HASS_", "OMLX_",
    "AUDIOBOOKSHELF_", "DUPLEXJEV_", "LAYA_", "ANYJEV_", "DECISIONS_",
    "HOSTED_CAP_", "ROUTER_OPENAI_", "OLLAMA_", "MISTRAL_", "GROQ_", "COHERE_",
    "TOGETHER_", "FIREWORKS_", "PERPLEXITY_", "DEEPSEEK_", "AZURE_OPENAI_",
)
_BLOCKED_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY", "_API_TOKEN", "_AUTH_TOKEN", "_ACCESS_TOKEN", "_SECRET",
    "_CLIENT_SECRET", "_PRIVATE_KEY",
)

FAKE_DEVICES: tuple[HaDevice, ...] = (
    HaDevice(name="Kitchen light", domain="light", entity_id="light.kitchen", can=("brightness",)),
    HaDevice(name="Living room light", domain="light", entity_id="light.living_room", can=("brightness",)),
    HaDevice(name="Office lamp", domain="light", entity_id="light.office_lamp", can=("brightness",)),
    HaDevice(name="Porch light", domain="switch", entity_id="switch.porch"),
)

FAKE_STATES: dict[str, dict[str, Any]] = {
    "light.kitchen": {"entity_id": "light.kitchen", "state": "off", "attributes": {"friendly_name": "Kitchen light", "brightness": 0}},
    "light.living_room": {"entity_id": "light.living_room", "state": "on", "attributes": {"friendly_name": "Living room light", "brightness": 204}},
    "light.office_lamp": {"entity_id": "light.office_lamp", "state": "off", "attributes": {"friendly_name": "Office lamp", "brightness": 0}},
    "switch.porch": {"entity_id": "switch.porch", "state": "off", "attributes": {"friendly_name": "Porch light"}},
    "weather.forecast_home": {
        "entity_id": "weather.forecast_home",
        "state": "partlycloudy",
        "attributes": {"temperature": 18, "temperature_unit": "C", "humidity": 55, "wind_speed": 10},
    },
    "sensor.office_temperature": {
        "entity_id": "sensor.office_temperature",
        "state": "20.5",
        "attributes": {"unit_of_measurement": "C", "friendly_name": "Office temperature"},
    },
}

# Fixed synthetic household cases (no real names). Includes tricky utterances that show where skills still hand off.
E2E_CASES: tuple[dict[str, Any], ...] = (
    {"id": "timer_set", "text": "Set a pasta timer for ten minutes.", "expected": "skill", "expected_skill": "timer_set", "expected_tools": ["set_timer"]},
    {"id": "timer_query", "text": "How long is left on my timer?", "expected": "skill", "expected_skill": "timer_query", "expected_tools": ["query_timer"]},
    {"id": "timer_cancel", "text": "Cancel the pasta timer.", "expected": "skill", "expected_skill": "timer_cancel", "expected_tools": ["cancel_timer"]},
    {"id": "timer_compound", "text": "Set a five minute timer and also turn off the kitchen light.", "expected": "chat", "expected_skill": None},
    {"id": "light_kitchen_on", "text": "Turn on the kitchen light.", "expected": "skill", "expected_skill": "lights", "expected_tools": ["home_assistant"]},
    {"id": "light_living_dim", "text": "Dim the living room light to thirty percent.", "expected": "skill", "expected_skill": "lights", "expected_tools": ["home_assistant"]},
    {"id": "light_porch_off", "text": "Turn off the porch light.", "expected": "skill", "expected_skill": "lights", "expected_tools": ["home_assistant"]},
    {"id": "light_ambiguous", "text": "Turn on the lights.", "expected": "skill", "expected_skill": "lights", "expected_tools": [], "expected_reply_any": ["which", "did you mean"]},
    {"id": "weather_today", "text": "What is the weather today?", "expected": "skill", "expected_skill": "weather_query", "expected_tools": ["weather"]},
    {"id": "weather_tomorrow", "text": "Will it rain tomorrow?", "expected": "skill", "expected_skill": "weather_query", "expected_tools": ["weather"]},
    {"id": "weather_this_week", "text": "What is the weather like this week?", "expected": "skill", "expected_skill": "weather_query", "expected_tools": ["weather"]},
    {"id": "alarm_set_7am", "text": "Set an alarm for seven a.m.", "expected": "skill", "expected_skill": "alarms", "expected_tools": ["alarms"]},
    {"id": "alarm_set_8pm", "text": "Set an alarm for eight p.m.", "expected": "skill", "expected_skill": "alarms", "expected_tools": ["alarms"]},
    {"id": "alarm_remove_sunday", "text": "Remove all alarms of sunday.", "expected": "skill", "expected_skill": "alarms", "expected_tools": ["alarms"]},
    {"id": "reminder_trash", "text": "Remind me to take out the trash at six p.m.", "expected": "skill", "expected_skill": "reminders", "expected_tools": ["reminders"]},
    {"id": "reminder_kitchen_scope", "text": "Remind everyone in the kitchen to wash hands.", "expected": "skill", "expected_skill": "reminders", "expected_tools": [], "expected_reply_any": ["one person", "by name", "which", "who"]},
    {"id": "announce_dinner", "text": "Announce dinner is ready.", "expected": "skill", "expected_skill": "announce", "expected_tools": ["announce"]},
    {"id": "chat_octopus", "text": "Tell me a fun fact about octopuses.", "expected": "chat", "expected_skill": None},
    {"id": "chat_sky", "text": "Why is the sky blue?", "expected": "chat", "expected_skill": None},
    {"id": "chat_capital", "text": "What is the capital of Japan?", "expected": "chat", "expected_skill": None},
)

STEP_KEYS: tuple[str, ...] = (
    "policy_setup",
    "addressed",
    "router",
    "home_read",
    "classify",
    "llm_step0",
    "tool_step0",
    "first_delta",
    "core_total",
)

SOURCE_DIRS: tuple[Path, ...] = (
    ROOT / "core-py" / "household",
    ROOT / "libs" / "onmysayso-router" / "src" / "onmysayso_router",
    ROOT / "libs" / "onmysayso-tools" / "src" / "onmysayso_tools",
)


def is_blocked_env_name(name: str) -> bool:
    """True for ``ONMYSAYSO_*`` variables and provider/secret env vars that must never enter e2e runs."""
    up = name.upper()
    return up.startswith(_BLOCKED_ENV_PREFIXES) or up.endswith(_BLOCKED_ENV_SUFFIXES)


def clean_child_env(environ: Mapping[str, str], *, keep_keys: Sequence[str] = ()) -> dict[str, str]:
    """Build a minimal allowlisted env, dropping every ``ONMYSAYSO_*`` and provider/secret key."""
    explicit = {k for k in keep_keys if k and not is_blocked_env_name(k)}
    out: dict[str, str] = {}
    for k, v in environ.items():
        if is_blocked_env_name(k):
            continue
        if k in _KEEP_ENV_EXACT or k.startswith(_KEEP_ENV_PREFIXES) or k in explicit:
            out[k] = v
    return out


@contextlib.contextmanager
def _isolated_env(*, keep_keys: Sequence[str] = ()) -> Iterator[None]:
    snapshot = dict(os.environ)
    kept = clean_child_env(snapshot, keep_keys=keep_keys)
    os.environ.clear()
    os.environ.update(kept)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def _normalize_host(raw: str) -> str:
    return raw.strip().lower().strip("[]").rstrip(".")


def _parse_endpoint(url: str | None) -> tuple[str, int] | None:
    if not url:
        return None
    parts = urlsplit(url)
    if not parts.hostname:
        return None
    host = _normalize_host(parts.hostname)
    port = parts.port if parts.port is not None else (443 if parts.scheme.lower() == "https" else 80)
    return (host, int(port))


def _is_loopback_host(host: str) -> bool:
    h = _normalize_host(host)
    if not h:
        return False
    if h == "localhost" or h.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(h.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


class _EgressGuard:
    """In-process guard allowing only loopback and caller-named model server ``(host, port)`` pairs.

    Also stubs ``web_search``, ``fetch_url``, Open-Meteo weather fetches, and ``ToolContext`` network hooks
    (``opener``, ``resolve``, ``dial``) so dry-run e2e turns cannot reach external hosts.
    """

    def __init__(self, allowed_endpoints: Sequence[tuple[str, int]] = ()) -> None:
        self._lock = threading.Lock()
        self.allowed_endpoints: frozenset[tuple[str, int]] = frozenset(
            (_normalize_host(h), int(p)) for h, p in allowed_endpoints if h
        )
        self.allowed_hosts: frozenset[str] = frozenset(h for h, _ in self.allowed_endpoints)
        self._resolved_allowed: set[tuple[str, int]] = set(self.allowed_endpoints)
        self.blocked_count = 0
        self.blocked_kinds: list[str] = []
        self.stub_calls: dict[str, int] = {}
        self._orig_getaddrinfo: Any = None
        self._orig_connect: Any = None
        self._orig_connect_ex: Any = None
        self._orig_sendto: Any = None
        self._orig_dispatch: Any = None
        self._orig_open_meteo_fetch: Any = None
        self._orig_fetch_open_meteo: Any = None
        self._orig_tool_fns: dict[str, Any] = {}

    def _record_block(self, kind: str) -> None:
        with self._lock:
            self.blocked_count += 1
            if len(self.blocked_kinds) < 20:
                self.blocked_kinds.append(kind)

    def _record_stub(self, name: str) -> None:
        with self._lock:
            self.stub_calls[name] = self.stub_calls.get(name, 0) + 1

    def _is_host_allowed_for_dns(self, host: Any) -> bool:
        if host is None:
            return True
        text = host.decode("ascii", "replace") if isinstance(host, (bytes, bytearray)) else str(host)
        h = _normalize_host(text)
        if not h:
            return True
        return _is_loopback_host(h) or h in self.allowed_hosts

    def _is_addr_allowed(self, family: int, address: Any) -> bool:
        if family not in (socket.AF_INET, socket.AF_INET6):
            return True
        if not isinstance(address, tuple) or len(address) < 2:
            return False
        raw_host, raw_port = address[0], address[1]
        host = _normalize_host(raw_host.decode("ascii", "replace") if isinstance(raw_host, (bytes, bytearray)) else str(raw_host))
        try:
            port = int(raw_port)
        except (TypeError, ValueError):
            return False
        if _is_loopback_host(host):
            return True
        with self._lock:
            return (host, port) in self._resolved_allowed

    def __enter__(self) -> _EgressGuard:
        guard = self
        self._orig_getaddrinfo = socket.getaddrinfo
        self._orig_connect = socket.socket.connect
        self._orig_connect_ex = socket.socket.connect_ex
        self._orig_sendto = socket.socket.sendto
        self._orig_dispatch = core_tools.dispatch
        self._orig_open_meteo_fetch = core_tools._open_meteo_fetch
        self._orig_fetch_open_meteo = core_tools.fetch_open_meteo

        orig_getaddrinfo = self._orig_getaddrinfo
        orig_connect = self._orig_connect
        orig_connect_ex = self._orig_connect_ex
        orig_sendto = self._orig_sendto
        orig_dispatch = self._orig_dispatch

        def _guarded_getaddrinfo(host: Any, port: Any, family: int = 0, type: int = 0, proto: int = 0, flags: int = 0) -> Any:
            if not guard._is_host_allowed_for_dns(host):
                guard._record_block("getaddrinfo")
                raise PermissionError("egress_blocked:getaddrinfo")
            res = orig_getaddrinfo(host, port, family, type, proto, flags)
            if host is not None:
                h = _normalize_host(host.decode("ascii", "replace") if isinstance(host, (bytes, bytearray)) else str(host))
                allowed_ports = [p for ah, p in guard.allowed_endpoints if ah == h]
                if allowed_ports:
                    with guard._lock:
                        for entry in res:
                            sockaddr = entry[4]
                            if isinstance(sockaddr, tuple) and sockaddr:
                                ip_str = _normalize_host(str(sockaddr[0]))
                                for ap in allowed_ports:
                                    guard._resolved_allowed.add((ip_str, ap))
            return res

        def _guarded_connect(sock_self: socket.socket, address: Any) -> Any:
            if not guard._is_addr_allowed(sock_self.family, address):
                guard._record_block("connect")
                raise PermissionError("egress_blocked:connect")
            return orig_connect(sock_self, address)

        def _guarded_connect_ex(sock_self: socket.socket, address: Any) -> Any:
            if not guard._is_addr_allowed(sock_self.family, address):
                guard._record_block("connect_ex")
                raise PermissionError("egress_blocked:connect_ex")
            return orig_connect_ex(sock_self, address)

        def _guarded_sendto(sock_self: socket.socket, data: Any, *args: Any) -> Any:
            addr = args[-1] if args else None
            if not guard._is_addr_allowed(sock_self.family, addr):
                guard._record_block("sendto")
                raise PermissionError("egress_blocked:sendto")
            return orig_sendto(sock_self, data, *args)

        def _blocked_opener(*_a: Any, **_k: Any) -> Any:
            guard._record_block("tool_opener")
            raise PermissionError("egress_blocked:tool_opener")

        def _blocked_resolve(*_a: Any, **_k: Any) -> list[str]:
            guard._record_block("tool_resolve")
            raise PermissionError("egress_blocked:tool_resolve")

        def _blocked_dial(*_a: Any, **_k: Any) -> socket.socket:
            guard._record_block("tool_dial")
            raise PermissionError("egress_blocked:tool_dial")

        def _stub_web_search(_ctx: Any, _args: dict[str, Any]) -> str:
            guard._record_stub("web_search")
            return json.dumps({"provider": "stub", "results": []})

        def _stub_fetch_url(_ctx: Any, _args: dict[str, Any]) -> str:
            guard._record_stub("fetch_url")
            return "stub: offline benchmark (network disabled)"

        def _stub_open_meteo(*_a: Any, **_k: Any) -> Any:
            guard._record_block("weather_open_meteo")
            raise PermissionError("egress_blocked:weather_open_meteo")

        def _guarded_dispatch(name: str, args: dict[str, Any], ctx: Any) -> str:
            safe_ctx = dataclasses.replace(
                ctx,
                opener=_blocked_opener,
                resolve=_blocked_resolve,
                dial=_blocked_dial,
            )
            return orig_dispatch(name, args, safe_ctx)

        socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
        socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
        socket.socket.sendto = _guarded_sendto  # type: ignore[method-assign]
        core_tools.dispatch = _guarded_dispatch  # type: ignore[assignment]
        core_tools._open_meteo_fetch = _stub_open_meteo  # type: ignore[assignment]
        core_tools.fetch_open_meteo = _stub_open_meteo  # type: ignore[assignment]
        for tool_name, stub_fn in (("web_search", _stub_web_search), ("fetch_url", _stub_fetch_url)):
            tool = core_tools.BY_NAME.get(tool_name)
            if tool is not None:
                self._orig_tool_fns[tool_name] = tool.fn
                tool.fn = stub_fn
        return self

    def __exit__(self, *_exc: Any) -> None:
        for tool_name, orig_fn in self._orig_tool_fns.items():
            tool = core_tools.BY_NAME.get(tool_name)
            if tool is not None:
                tool.fn = orig_fn
        self._orig_tool_fns.clear()
        core_tools.fetch_open_meteo = self._orig_fetch_open_meteo  # type: ignore[assignment]
        core_tools._open_meteo_fetch = self._orig_open_meteo_fetch  # type: ignore[assignment]
        core_tools.dispatch = self._orig_dispatch  # type: ignore[assignment]
        socket.socket.sendto = self._orig_sendto  # type: ignore[method-assign]
        socket.socket.connect_ex = self._orig_connect_ex  # type: ignore[method-assign]
        socket.socket.connect = self._orig_connect  # type: ignore[method-assign]
        socket.getaddrinfo = self._orig_getaddrinfo  # type: ignore[assignment]


def _valid_score_map(scores: Any, expected_keys: set[str]) -> bool:
    if not isinstance(scores, Mapping) or set(scores) != expected_keys:
        return False
    for v in scores.values():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return False
    return True


class _CountingDecisionClient:
    """Thread-safe proxy counting every decision call and failure (exceptions or invalid score maps)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.calls = 0
        self.failures = 0

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self.calls, self.failures

    def _note(self, *, failed: bool) -> None:
        with self._lock:
            self.calls += 1
            if failed:
                self.failures += 1

    def choose(self, model: str, state_json: str, instructions: str, options: dict[str, str]) -> Any:
        try:
            res = self._inner.choose(model, state_json, instructions, options)
        except Exception:
            self._note(failed=True)
            raise
        scores = res[0] if isinstance(res, tuple) and res else None
        self._note(failed=not _valid_score_map(scores, set(options)))
        return res

    def _choose_many(self, model: str, state_json: str, prompts: dict[str, tuple[str, dict[str, str]]]) -> Any:
        try:
            res = self._inner.choose_many(model, state_json, prompts)
        except Exception:
            self._note(failed=True)
            raise
        raw_ans = res[0] if isinstance(res, tuple) and res else None
        ok = isinstance(raw_ans, Mapping) and all(
            _valid_score_map(raw_ans.get(k), set(opts))
            for k, (_instr, opts) in prompts.items()
        )
        self._note(failed=not ok)
        return res

    def _systemone(self, model: str, state_json: str, questions: dict[str, str]) -> Any:
        try:
            res = self._inner.systemone(model, state_json, questions)
        except Exception:
            self._note(failed=True)
            raise
        raw_ans = res[0] if isinstance(res, tuple) and res else None
        self._note(failed=not isinstance(raw_ans, Mapping))
        return res

    def __getattr__(self, name: str) -> Any:
        if name == "choose_many":
            if not hasattr(self._inner, "choose_many"):
                raise AttributeError(name)
            return self._choose_many
        if name == "systemone":
            if not hasattr(self._inner, "systemone"):
                raise AttributeError(name)
            return self._systemone
        return getattr(self._inner, name)


class _FakeDryRunHa(HaClient):
    """In-memory dry-run ``HaClient`` that never touches the network."""

    def __init__(self) -> None:
        super().__init__(
            token="dry-run-fake-token",
            url="http://127.0.0.1:0",
            dry_run=True,
            allowlist=OFFICE_LIGHTS,
            office_light=OFFICE_LIGHT,
        )
        self._states = {k: dict(v) for k, v in FAKE_STATES.items()}

    def exposed_devices(self, limit: int = 150) -> list[HaDevice]:
        return list(FAKE_DEVICES[:limit])

    def restricted_names(self) -> list[tuple[str, str]]:
        return []

    def light_areas(self) -> dict[str, str]:
        return {
            "light.kitchen": "kitchen",
            "light.living_room": "living room",
            "light.office_lamp": "office",
        }

    def state(self, entity_id: str) -> dict[str, Any]:
        self.calls.append({"path": f"/api/states/{entity_id}", "dry_run": True})
        if entity_id in self._states:
            return dict(self._states[entity_id])
        return {"entity_id": entity_id, "state": "unknown", "attributes": {}}

    def weather_forecast(self, entity_id: str, kind: str) -> list[dict[str, Any]]:
        self.calls.append({"path": f"/api/services/weather/get_forecasts:{kind}", "dry_run": True})
        return [
            {"datetime": "2027-01-01T12:00:00Z", "condition": "partlycloudy", "temperature": 18, "templow": 9},
            {"datetime": "2027-01-02T12:00:00Z", "condition": "rainy", "temperature": 12, "templow": 6},
        ]

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        self.calls.append({"method": method, "path": path, "dry_run": True})
        return {"ok": True}


class _FakeConn:
    """Minimal in-memory connection accepted by ``HouseholdBrain.reply``."""

    def __init__(self, room: str = BENCH_ROOM) -> None:
        self.room = room
        self.busy = False
        self.caps: dict[str, Any] = {}
        self.sent: list[Any] = []

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)


class _CoreTurnCapture(logging.Handler):
    """Captures the structured privacy-safe ``core_turn`` JSON emitted by ``core_py.brain``."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if not msg.startswith("core_turn "):
            return
        try:
            payload = json.loads(msg[len("core_turn "):])
        except ValueError:
            return
        if isinstance(payload, dict):
            self.records.append(payload)


def cases_hash(cases: Sequence[dict[str, Any]] = E2E_CASES) -> str:
    raw = json.dumps(list(cases), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def runner_hash() -> str:
    data = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:16]


def sources_hash() -> str:
    """Deterministic 16-hex hash covering this runner plus core, router, and skill/tool Python sources."""
    h = hashlib.sha256()
    me = Path(__file__).resolve()
    files: list[Path] = [me]
    for base in SOURCE_DIRS:
        if base.is_dir():
            files.extend(sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts))
    for path in files:
        try:
            rel = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            rel = path.name
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\n--\n")
    return h.hexdigest()[:16]


def _p95(values: list[float]) -> float | None:
    if len(values) < MIN_P95_SAMPLES:
        return None
    val = percentile(values, 95)
    return round(val, 2) if val is not None else None


def _wrap_skills_for_field_names(registry: SkillRegistry, sink: list[str]) -> SkillRegistry:
    """Wrap ``read_args`` only to record extracted field NAMES (never values) while calling the real reader."""
    wrapped = []
    for skill in registry.all():
        orig_read = skill.read_args

        def _make_reader(fn: Callable[..., Any]) -> Callable[..., Any]:
            def _wrapped_read(*args: Any, **kwargs: Any) -> Any:
                res = fn(*args, **kwargs)
                params = getattr(res, "args", None)
                if isinstance(params, dict):
                    sink.extend(sorted(str(k) for k in params))
                elif isinstance(res, dict):
                    sink.extend(sorted(str(k) for k in res))
                return res
            return _wrapped_read

        wrapped.append(dataclasses.replace(skill, read_args=_make_reader(orig_read)))
    return SkillRegistry(wrapped)


def _check_local_url(url: str | None, label: str) -> None:
    if not url:
        return
    if not on_house_network(url):
        raise ValueError(f"{label} must be on the house/loopback network for dry-run e2e")


def _build_config(
    state_dir: Path,
    *,
    chat_url: str,
    chat_model: str,
    chat_api_key_env: str | None,
    decision_url: str | None,
    decision_model: str | None,
    decision_api_key_env: str | None,
    decision_mode: str,
) -> tuple[Any, dict[str, str]]:
    env: dict[str, str] = {}
    if chat_api_key_env and not is_blocked_env_name(chat_api_key_env) and chat_api_key_env in os.environ:
        env[chat_api_key_env] = os.environ[chat_api_key_env]
    if decision_api_key_env and not is_blocked_env_name(decision_api_key_env) and decision_api_key_env in os.environ:
        env[decision_api_key_env] = os.environ[decision_api_key_env]

    token_sha = hashlib.sha256(BENCH_TOKEN.encode("utf-8")).hexdigest()
    llm_cfg: dict[str, Any] = {
        "url": chat_url,
        "model": chat_model,
        "private_capable": True,
    }
    if chat_api_key_env and chat_api_key_env in env:
        llm_cfg["api_key_env"] = chat_api_key_env

    routes = [r for r in BUILTIN_ROUTE_NAMES if r != "books"]
    decisions_cfg: dict[str, Any] = {
        "router": decision_mode,
        "routes": routes,
        "target_picker": "model" if decision_mode == "local" else "exact",
        "addressed": "off",
    }
    if decision_mode == "local":
        assert decision_url and decision_model
        local_cfg: dict[str, Any] = {"url": decision_url, "model": decision_model, "private_capable": True}
        if decision_api_key_env and decision_api_key_env in env:
            local_cfg["api_key_env"] = decision_api_key_env
        decisions_cfg["local"] = local_cfg

    raw = {
        "version": 1,
        "state_dir": str(state_dir),
        "turn_deadline_s": 30.0,
        "devices": [
            {
                "device_id": BENCH_DEVICE_ID,
                "token_sha256": token_sha,
                "user": BENCH_USER,
                "ceiling": "adult",
                "default_mode": "normal",
            }
        ],
        "llm": llm_cfg,
        "ha": {
            "url": "http://127.0.0.1:0",
            "dry_run": True,
            "home_tool": True,
        },
        "weather": {"source": "home_assistant"},
        "announce": {"mode": "ws_only"},
        "decisions": decisions_cfg,
    }
    return parse_config(raw, environ=env), env


def _grade_case(
    case: Mapping[str, Any],
    *,
    via: str,
    skill: str | None,
    tools: Sequence[str],
    outcome: str,
    reply: str,
) -> tuple[bool, bool, bool, bool]:
    """Return ``(expected_result_ok, wrong_pick, skill_handled_ok, no_chat_model_ok)``."""
    expected = str(case["expected"])
    expected_skill = str(case["expected_skill"]) if case.get("expected_skill") else None
    needed_chat_model = via == "model"
    wrong_pick = via == "decision" and (
        (expected == "skill" and skill != expected_skill)
        or expected == "chat"
    )
    expected_skill_ran = (
        expected == "skill"
        and via == "decision"
        and expected_skill is not None
        and skill == expected_skill
    )
    exp_tools = case.get("expected_tools")
    exp_reply_any = case.get("expected_reply_any")
    result_ok = outcome == "complete" and bool(reply)
    if result_ok and isinstance(exp_tools, (list, tuple)) and exp_tools:
        result_ok = all(str(t) in tools for t in exp_tools)
    if result_ok and isinstance(exp_reply_any, (list, tuple)) and exp_reply_any:
        low = reply.lower()
        result_ok = any(str(sub).lower() in low for sub in exp_reply_any)
    skill_handled_ok = expected_skill_ran and result_ok
    no_chat_model_ok = (not needed_chat_model) and skill_handled_ok
    return result_ok, wrong_pick, skill_handled_ok, no_chat_model_ok


def summarize_e2e_results(
    case_rows: Sequence[dict[str, Any]],
    *,
    case_set_version: str = E2E_CASE_SET_VERSION,
    case_hash: str,
    runner_hash_val: str,
    sources_hash_val: str,
    decision_mode: str,
    decision_model: str | None,
    decision_calls: int,
    decision_failures: int,
    blocked_egress_attempts: int,
    total_cases: int | None = None,
    timed_out: bool = False,
) -> dict[str, Any]:
    """Summarize per-case e2e rows into the structured JSON payload emitted by ``evals.hardware.e2e``."""
    step_samples: dict[str, list[float]] = {k: [] for k in STEP_KEYS}
    for r in case_rows:
        ms = r.get("ms")
        if not isinstance(ms, dict):
            continue
        for k in STEP_KEYS:
            v = ms.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                step_samples[k].append(round(float(v), 2))

    finished = len(case_rows)
    n = total_cases if total_cases is not None else finished
    missing = max(0, n - finished)
    completed = sum(1 for r in case_rows if r["outcome"] == "complete")
    errors = sum(1 for r in case_rows if r["outcome"] not in ("complete", "ignored")) + missing
    no_chat_count = sum(1 for r in case_rows if r.get("no_chat_model_ok"))
    skill_handled_count = sum(1 for r in case_rows if r.get("skill_handled_ok"))
    skill_expected = [r for r in case_rows if r["expected"] == "skill"]
    skill_expected_no_chat = sum(1 for r in skill_expected if r.get("no_chat_model_ok"))

    handons: list[dict[str, str | None]] = []
    wrong_picks: list[dict[str, str | None]] = []
    for r in case_rows:
        if r.get("wrong_pick"):
            wrong_picks.append({
                "case_id": r["id"],
                "expected": r["expected"],
                "expected_skill": r["expected_skill"],
                "picked_skill": r["skill"],
                "via": r["via"],
                "reason": r["handon_reason"] or ("wrong_skill" if r["expected"] == "skill" else "chat_routed_to_skill"),
            })
        elif r["expected"] == "skill" and (r["needed_chat_model"] or not r.get("skill_handled_ok")):
            handons.append({
                "case_id": r["id"],
                "expected_skill": r["expected_skill"],
                "via": r["via"],
                "reason": r["handon_reason"] or ("unexpected_result" if r["via"] == "decision" else "fell_through_to_chat_model"),
            })

    step_latency_ms: dict[str, dict[str, float | int | None]] = {}
    for k, vals in step_samples.items():
        if not vals:
            continue
        med = median(vals)
        step_latency_ms[k] = {
            "p50_ms": round(med, 2) if med is not None else None,
            "p95_ms": _p95(vals),
            "n": len(vals),
        }

    wrong_pick_count = len(wrong_picks)
    denom = finished if timed_out else n
    return {
        "case_set_version": case_set_version,
        "case_hash": case_hash,
        "runner_hash": runner_hash_val,
        "sources_hash": sources_hash_val,
        "decision_mode": decision_mode,
        "decision_model": decision_model if decision_mode == "local" else None,
        "decision_calls": decision_calls,
        "decision_failures": decision_failures,
        "blocked_egress_attempts": blocked_egress_attempts,
        "timed_out": timed_out,
        "n": n,
        "completed": completed,
        "errors": errors,
        "no_chat_model_count": no_chat_count,
        "no_chat_model_rate": round(no_chat_count / denom, 4) if denom else None,
        "skill_handled_count": skill_handled_count,
        "skill_handled_rate": round(skill_handled_count / denom, 4) if denom else None,
        "skill_expected_n": len(skill_expected),
        "skill_expected_no_chat": skill_expected_no_chat,
        "wrong_pick_count": wrong_pick_count,
        "wrong_pick_rate": round(wrong_pick_count / denom, 4) if denom else None,
        "wrong_picks": wrong_picks,
        "skill_handons": handons,
        "step_latency_ms": step_latency_ms,
        "cases": list(case_rows),
    }


def _write_jsonl_line(fh: Any, obj: dict[str, Any]) -> None:
    if fh is None:
        return
    fh.write(json.dumps(obj, allow_nan=False) + "\n")
    fh.flush()


async def run_e2e(
    *,
    chat_url: str,
    chat_model: str,
    chat_api_key_env: str | None = None,
    decision_url: str | None = None,
    decision_model: str | None = None,
    decision_api_key_env: str | None = None,
    cases: Sequence[dict[str, Any]] = E2E_CASES,
    chat_client: Any = None,
    local_decision_client: Any = None,
    check_network: bool = True,
    cases_out: Path | None = None,
) -> dict[str, Any]:
    """Execute ``cases`` through the real ``HouseholdBrain`` in dry-run mode and return structured metrics."""
    if check_network:
        _check_local_url(chat_url, "chat_url")
        _check_local_url(decision_url, "decision_url")

    decision_mode = "local" if (local_decision_client is not None or (decision_url and decision_model)) else "off"
    eff_dec_model = (
        decision_model or ("injected-local" if local_decision_client is not None else None)
        if decision_mode == "local"
        else None
    )
    c_hash = cases_hash(cases)
    r_hash = runner_hash()
    s_hash = sources_hash()
    allowed_endpoints = [ep for ep in (_parse_endpoint(chat_url), _parse_endpoint(decision_url)) if ep is not None]
    keep_keys = [k for k in (chat_api_key_env, decision_api_key_env) if k and not is_blocked_env_name(k)]

    with (
        _isolated_env(keep_keys=keep_keys),
        _EgressGuard(allowed_endpoints) as egress,
        tempfile.TemporaryDirectory(prefix="onmysayso-e2e-") as td,
    ):
        cfg, _ = _build_config(
            Path(td),
            chat_url=chat_url,
            chat_model=chat_model,
            chat_api_key_env=chat_api_key_env,
            decision_url=decision_url or ("http://127.0.0.1:0" if local_decision_client is not None else None),
            decision_model=eff_dec_model,
            decision_api_key_env=decision_api_key_env,
            decision_mode=decision_mode,
        )
        raw_dec_client = local_decision_client
        if decision_mode == "local" and raw_dec_client is None and cfg.decisions.local is not None:
            from onmysayso_router.route import OpenAIChoiceClient

            from household.skill_router import ROUTER_TIMEOUT_S

            ep = cfg.decisions.local
            raw_dec_client = OpenAIChoiceClient(
                ep.url, ep.model, api_key=ep.api_key, timeout=ROUTER_TIMEOUT_S, headers=ep.headers, body=ep.body
            )
        dec_proxy = _CountingDecisionClient(raw_dec_client) if raw_dec_client is not None else None
        brain = HouseholdBrain(cfg, local_decision_client=dec_proxy)
        fake_ha = _FakeDryRunHa()
        home_tool = HomeTool(fake_ha, known_rooms=("kitchen", "living room", "office", "porch"))
        home_tool.refresh()
        old_place = brain._places[DEFAULT_PLACE]
        brain._places[DEFAULT_PLACE] = dataclasses.replace(old_place, ha=fake_ha, home=home_tool)
        if chat_client is not None:
            brain._local_llm = chat_client
        field_sink: list[str] = []
        brain._skills = _wrap_skills_for_field_names(brain._skills, field_sink)

        device = make_device(BENCH_DEVICE_ID, BENCH_TOKEN, user=BENCH_USER)
        capture = _CoreTurnCapture()
        brain_logger = logging.getLogger("core_py.brain")
        old_level = brain_logger.level
        brain_logger.addHandler(capture)
        if old_level == logging.NOTSET or old_level > logging.INFO:
            brain_logger.setLevel(logging.INFO)

        case_rows: list[dict[str, Any]] = []
        out_fh: Any = None
        try:
            if cases_out is not None:
                cases_out.parent.mkdir(parents=True, exist_ok=True)
                out_fh = cases_out.open("w", encoding="utf-8")
                _write_jsonl_line(out_fh, {
                    "_meta": {
                        "case_set_version": E2E_CASE_SET_VERSION,
                        "case_hash": c_hash,
                        "runner_hash": r_hash,
                        "sources_hash": s_hash,
                        "decision_mode": decision_mode,
                        "decision_model": eff_dec_model,
                        "total_cases": len(cases),
                    }
                })
            for idx, case in enumerate(cases, 1):
                conn = _FakeConn(room=BENCH_ROOM)
                await brain.on_connect(device, conn)
                cid = str(case["id"])
                text = str(case["text"])
                expected = str(case["expected"])
                expected_skill = case.get("expected_skill")
                capture.records.clear()
                field_sink.clear()
                dec_before = dec_proxy.snapshot() if dec_proxy is not None else (0, 0)
                egress_before = egress.blocked_count
                chunks: list[str] = []
                t0 = time.perf_counter()
                err_cls: str | None = None
                try:
                    async for piece in brain.reply(
                        conn=conn,
                        device=device,
                        turn_id=f"e2e-{idx}",
                        text=text,
                        mode="normal",
                        guest=False,
                        child=False,
                    ):
                        if isinstance(piece, str):
                            chunks.append(piece)
                except Exception as exc:  # noqa: BLE001 - record error class without aborting remaining cases
                    err_cls = type(exc).__name__
                finally:
                    brain.on_disconnect(device, conn)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                dec_after = dec_proxy.snapshot() if dec_proxy is not None else (0, 0)
                reply = "".join(chunks).strip()
                rec = capture.records[-1] if capture.records else {}
                raw_route = rec.get("route")
                route: dict[str, Any] = raw_route if isinstance(raw_route, dict) else {}
                raw_ms = rec.get("ms")
                ms: dict[str, Any] = raw_ms if isinstance(raw_ms, dict) else {}
                via = str(route.get("via") or ("error" if err_cls else "unknown"))
                skill_val = route.get("skill")
                skill = str(skill_val) if isinstance(skill_val, str) else None
                tools_val = route.get("tools")
                tools = [str(t) for t in tools_val] if isinstance(tools_val, list) else []
                reason_val = route.get("reason")
                reason = str(reason_val) if isinstance(reason_val, str) else (f"error:{err_cls}" if err_cls else None)
                outcome = str(rec.get("outcome") or ("error" if err_cls else "unknown"))
                needed_chat_model = via == "model"
                result_ok, wrong_pick, skill_handled_ok, no_chat_model_ok = _grade_case(
                    case,
                    via=via,
                    skill=skill,
                    tools=tools,
                    outcome=outcome,
                    reply=reply,
                )
                step_ms: dict[str, float] = {}
                for k in STEP_KEYS:
                    v = ms.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        step_ms[k] = round(float(v), 2)
                if "core_total" not in step_ms:
                    step_ms["core_total"] = wall_ms

                row = {
                    "id": cid,
                    "expected": expected,
                    "expected_skill": str(expected_skill) if expected_skill else None,
                    "via": via,
                    "skill": skill,
                    "tools": tools,
                    "fields": sorted(set(field_sink)),
                    "handon_reason": reason,
                    "needed_chat_model": needed_chat_model,
                    "expected_result_ok": result_ok,
                    "wrong_pick": wrong_pick,
                    "skill_handled_ok": skill_handled_ok,
                    "no_chat_model_ok": no_chat_model_ok,
                    "decision_calls": dec_after[0] - dec_before[0],
                    "decision_failures": dec_after[1] - dec_before[1],
                    "blocked_egress_attempts": egress.blocked_count - egress_before,
                    "outcome": outcome,
                    "reply_non_empty": bool(reply),
                    "reply_chars": len(reply),
                    "ms": step_ms,
                }
                case_rows.append(row)
                _write_jsonl_line(out_fh, {"_case": row})
        finally:
            if out_fh is not None:
                out_fh.close()
            brain_logger.removeHandler(capture)
            brain_logger.setLevel(old_level)
            await brain.shutdown()

        total_dec_calls, total_dec_failures = dec_proxy.snapshot() if dec_proxy is not None else (0, 0)
        return summarize_e2e_results(
            case_rows,
            case_set_version=E2E_CASE_SET_VERSION,
            case_hash=c_hash,
            runner_hash_val=r_hash,
            sources_hash_val=s_hash,
            decision_mode=decision_mode,
            decision_model=eff_dec_model,
            decision_calls=total_dec_calls,
            decision_failures=total_dec_failures,
            blocked_egress_attempts=egress.blocked_count,
            total_cases=len(cases),
            timed_out=False,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the real-core dry-run end-to-end benchmark stage.")
    ap.add_argument("--chat-url", default=None)
    ap.add_argument("--chat-model", default=None)
    ap.add_argument("--chat-api-key-env", default=None)
    ap.add_argument("--decision-url", default=None)
    ap.add_argument("--decision-model", default=None)
    ap.add_argument("--decision-api-key-env", default=None)
    ap.add_argument("--cases-out", type=Path, default=None, help="incremental JSONL output for finished cases")
    ap.add_argument("--case-count", action="store_true", help="print the number of e2e cases and exit")
    a = ap.parse_args(argv)
    if a.case_count:
        print(len(E2E_CASES))
        return 0
    if not a.chat_url or not a.chat_model:
        ap.error("--chat-url and --chat-model are required")
    keep_keys = [k for k in (a.chat_api_key_env, a.decision_api_key_env) if k and not is_blocked_env_name(k)]
    kept = clean_child_env(os.environ, keep_keys=keep_keys)
    os.environ.clear()
    os.environ.update(kept)

    try:
        out = asyncio.run(
            run_e2e(
                chat_url=a.chat_url,
                chat_model=a.chat_model,
                chat_api_key_env=a.chat_api_key_env,
                decision_url=a.decision_url,
                decision_model=a.decision_model,
                decision_api_key_env=a.decision_api_key_env,
                cases_out=a.cases_out,
            )
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"error": type(exc).__name__}), file=sys.stderr)
        return 2
    print(json.dumps(out, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
