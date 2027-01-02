"""Architecture rules for the app (apps/ptt-demo) and the libs, checked on the source (AST), each with a seeded
violation that must fail.

1. Only the egress modules (app and libs) may open outbound connections (import an HTTP or socket library).
2. Every ``<x>.router.route(...)`` call passes ``private=`` (HedgedRouter must be told the turn's privacy).
3. fetch_url goes through ``guarded_get``, which goes through ``check_target``; neither uses urlopen.
4. HA writes: every non-GET ``self._req`` in ha.py sits in a function that calls ``check_allowed``,
   and nothing outside ha.py calls ``_req``.
5. Repo-wide (*.py, *.sh, scripts/, workflows): every ``git diff`` / ``git show`` / ``git log -p`` passes
   ``--no-ext-diff``. A user's external diff driver (difftastic) otherwise replaces the patch with side-by-side
   text, as it did to a frozen eval seed. An empty ``GIT_EXTERNAL_DIFF=`` or ``-c diff.external=`` does NOT
   work (git then tries to run "" and dies), so only the flag counts.
6. Experiments: no tracked Python file outside ``spikes/`` imports ``spikes`` (none is in this repository today).

Limits of the authority rules (the section near the end): they are a SYNTACTIC heuristic over the AST of the shim and
tool sources. Aliases (``fn = shim.run``), ``functools.partial``, handler dicts and any dynamic dispatch are out of
reach, and "derived from the turn" is judged by names and annotations, not by types. They catch the careless and the
accidental regression, not a determined evasion. The real guarantee is type-level: stage 2 (mypy strict with a
non-optional ``TurnAccess`` and ``NewType`` principals).
"""

import ast
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PTT = ROOT / "apps" / "ptt-demo" / "src" / "ptt_demo"
# Rules 1-4 cover the app and the libs it runs: modules are keyed by file name (unique across these dirs).
WEB = ROOT / "apps" / "web-client" / "src" / "web_client"  # a listener: accepting connections is not egress
# core-py/household/llm.py is the only outbound HTTP client in the Python core (stdlib only); every other module
# under core-py/household/ opens no connections at all.
CORE_PY = ROOT / "core-py" / "household"
CORE_LLM = "core-py/household/llm.py"
CORE_LLM_ALLOWED_IMPORTS = {"http.client", "socket", "ssl"}  # no requests/httpx/aiohttp/websockets/urllib3/urllib.request
# The HA voice shim is scanned too: its server.py is the one egress module (oMLX on the main model server), keyed by exact path
# because the web client also has a server.py; allowlist.py, translate.py and __main__.py open no connections.
SHIM = ROOT / "apps" / "ha-voice-shim" / "src" / "ha_voice_shim"
SHIM_SERVER = "apps/ha-voice-shim/src/ha_voice_shim/server.py"
# The Chatterbox Wyoming TTS server is scanned too: a listener only (wyoming AsyncServer), so it is keyed by exact path
# (the web client also has a server.py) but is NOT in EGRESS: any network import or call in it is a violation.
CHATTERBOX = ROOT / "apps" / "ha-chatterbox-tts" / "src" / "ha_chatterbox_tts"
CHATTERBOX_SERVER = "apps/ha-chatterbox-tts/src/ha_chatterbox_tts/server.py"
# The speech-to-text server hears the household and only listens. mlx-audio downloads the model once, inside load_mlx.
STT = ROOT / "apps" / "mlx-stt-server" / "src" / "mlx_stt_server"
STT_SERVER = "apps/mlx-stt-server/src/mlx_stt_server/server.py"
# The LiveKit room agent is scanned too, every module keyed by exact path (the bare names config.py, token.py and
# server.py exist elsewhere). It connects out in five modules (the two Wyoming plugins, room_agent.py, room_probe.py, matrix_call.py)
# through the livekit and wyoming protocol libraries, which the generic network scan cannot see, so those get their
# own exact-path allowlist (LK_PROTOCOL); every module outside it (config.py, new ones) may import neither. The passive
# modules in PASSIVE_IMPORTS may import only what is listed there and never touch Room or connect. None of the four is in
# EGRESS: they stay under the generic scan (httpx, requests, sockets, asyncio.open_connection are violations there).
# room_agent.py's LLM client lives inside livekit-plugins-openai and talks to [llm] base_url, which config validation
# restricts to the house network unless the site sets allow_hosted_llm (see deploy/livekit/README.md).
LIVEKIT_AGENT = ROOT / "apps" / "livekit-agent" / "src" / "livekit_agent"
LK_REL = "apps/livekit-agent/src/livekit_agent/"
LK_CONNECT = {LK_REL + n for n in ("room_agent.py", "room_probe.py", "wyoming_stt.py", "wyoming_tts.py", "matrix_call.py")}
# types/CLI only: no connection. lk_transport.py wraps a room its caller already connected; brain.py is given an LLM client
# (built in room_agent.py from the same [llm] section and house-network rule) and only calls it.
LK_PROTOCOL = LK_CONNECT | {LK_REL + n for n in ("encryption.py", "token.py", "__main__.py", "lk_transport.py", "brain.py", "matrix_main.py", "silero_gate.py")}
# What every voice client shares: the core connection (core_brain.py, in EGRESS by exact path) and the Wyoming speech clients.
CLIENT_LIB = ROOT / "libs" / "onmysayso-client" / "src" / "onmysayso_client"
CL_REL = "libs/onmysayso-client/src/onmysayso_client/"
CL_CONNECT = {CL_REL + "wyoming_client.py"}
# The local satellite is scanned too. It opens no connection of its own: the core and the speech servers are reached only through
# onmysayso_client. echo.py alone may import livekit, for its audio processing module, and never names Room or connect.
SATELLITE = ROOT / "apps" / "local-satellite" / "src" / "local_satellite"
SAT_REL = "apps/local-satellite/src/local_satellite/"
# The ESPHome satellite: device.py is a client of the one voice device its config names (config.py: house network only), and
# audio_server.py only listens, for that device.
ESPHOME = ROOT / "apps" / "esphome-satellite" / "src" / "esphome_satellite"
ESP_REL = "apps/esphome-satellite/src/esphome_satellite/"
CORE_PY_PREFIX = "core-py/household/"
# The admin side only listens. Whether something answers it asks through onmysayso_infra's probes, and Home Assistant through HaClient.
ADMIN = ROOT / "apps" / "household-admin" / "src" / "household_admin"
ADMIN_REL = "apps/household-admin/src/household_admin/"
PATH_KEYED = {CHATTERBOX_SERVER, STT_SERVER, *(p.relative_to(ROOT).as_posix() for p in (*LIVEKIT_AGENT.glob("*.py"), *CLIENT_LIB.glob("*.py"), *SATELLITE.glob("*.py"), *ESPHOME.glob("*.py"), *ADMIN.rglob("*.py"), *CORE_PY.rglob("*.py")))}
SCANNED = (PTT, WEB, SHIM, CHATTERBOX, STT, LIVEKIT_AGENT, SATELLITE, ESPHOME, ADMIN, CORE_PY, *sorted((ROOT / "libs").glob("*/src/*")))
# Egress-equivalent modules: the only ones that may open connections. Each lib module listed is a client by design.
EGRESS = {"agent.py", "backends.py", "ha.py", "live.py", "tools.py", "audiobookshelf.py",  # app + onmysayso_tools
          "libs/onmysayso-tools/src/onmysayso_tools/mcp.py",  # the MCP servers of the core's config; exact path only
          "spotify.py",  # onmysayso_tools: two fixed Spotify hosts; only a short artist, album, track or playlist name leaves
          "opencode_go.py", "duplexjev.py", "local.py",  # onmysayso_providers (router's duplexjev.py: same name)
          "route.py",  # onmysayso_router: Jev / small-LLM routers call their servers
          "results.py", "local_bench.py", "router_eval.py",  # onmysayso_bench: host name, bench servers
          SHIM_SERVER, CORE_LLM, CL_REL + "core_brain.py",
          # onmysayso_voice: the three hosted voices (reply text only, and only where a household chose one); exact path only
          "libs/onmysayso-voice/src/onmysayso_voice/hosted_tts.py",
          "libs/onmysayso-memory/src/onmysayso_memory/honcho.py",
          "libs/onmysayso-memory/src/onmysayso_memory/storage_azure.py",
          # the Matrix adapter's homeserver / jwt-service client (aiohttp), keyed by exact path
          LK_REL + "matrix_client.py",
          ESP_REL + "device.py",
          # onmysayso_infra: the doctor's read-only probes (tcp connect, one http GET, stat, process list), exact path only
          "libs/onmysayso-infra/src/onmysayso_infra/probes.py",
          # onmysayso_infra: the wizard's ssh transport spawns ssh, ssh-keyscan, ssh-keygen and git and never opens a socket itself; exact path only
          "libs/onmysayso-infra/src/onmysayso_infra/ssh_transport.py",
          # onmysayso_books: KOReader sync protocol client (http only to private/localhost, else https), exact path only
          "libs/onmysayso-books/src/onmysayso_books/place.py"}
NET_PREFIXES = {"requests", "httpx", "httpx2", "aiohttp", "socket", "websockets", "websocket", "urllib3", "azure"}
NET_LIBS = {"urllib.request", "http.client", "socket", "requests", "httpx", "aiohttp", "websockets", "ssl",
            "urllib3", "websocket"}


def sources():
    out = {}
    for d in SCANNED:
        for p in sorted(d.rglob("*.py") if d in (CORE_PY, ADMIN) else d.glob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            # a path-keyed exemption never covers another file of that name
            key = rel if rel in EGRESS or rel in PATH_KEYED else p.name
            if key in out and key not in ("__init__.py", "__main__.py", "duplexjev.py"):
                raise AssertionError(f"duplicate module name {key}: rules key by file name")
            out[key] = out.get(key, "") + "\n" + p.read_text()
    return out


def net_imports(src: str) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names if a.name in NET_LIBS or a.name.split(".")[0] in (NET_LIBS - {"http"}) | {"azure"}}
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods = {n.module} | {f"{n.module}.{a.name}" for a in n.names}
            out |= {m for m in mods if m in NET_LIBS or m.split(".")[0] in NET_PREFIXES}
    return out


# Opening a connection without an HTTP library: asyncio streams, loops, raw sockets. Listening (start_server) is fine.
OUTBOUND_CALLS = {"open_connection", "open_unix_connection", "create_connection", "create_datagram_endpoint",
                  "getaddrinfo"}


def net_calls(src: str) -> set[str]:
    return {getattr(n.func, "attr", getattr(n.func, "id", "")) for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Call)} & OUTBOUND_CALLS


def egress_violations(files: dict[str, str]) -> list[str]:
    return [f"{name}: {sorted(m)}" for name, src in files.items()
            if name not in EGRESS and (m := net_imports(src) | net_calls(src))]


def protocol_imports(src: str) -> set[str]:
    """Top-level livekit / wyoming imports: connection-capable protocol libraries the generic network scan cannot see."""
    out = set()
    for n in ast.walk(ast.parse(src)):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else (
            [n.module] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else [])
        out |= {m for m in mods if m.split(".")[0] in ("livekit", "wyoming")}
    return out


def livekit_agent_violations(files: dict[str, str]) -> list[str]:
    return [f"{name}: {sorted(m)}" for name, src in files.items()
            if name.startswith((LK_REL, CL_REL, SAT_REL)) and name not in LK_PROTOCOL | CL_CONNECT | {SAT_REL + "echo.py"} and (m := protocol_imports(src))]


PASSIVE_IMPORTS = {  # exactly what each passive module may import (dotted: `from livekit import rtc` is "livekit.rtc")
    LK_REL + "lk_transport.py": {"__future__", "asyncio", "logging", "collections.abc", "typing", "livekit.rtc",
                                 "onmysayso_voice.speakerid.livekit", "onmysayso_voice.transport"},
    LK_REL + "brain.py": {"__future__", "typing", "livekit.agents.llm", "onmysayso_voice.speakerid.access"},
    SAT_REL + "echo.py": {"__future__", "typing", "livekit.rtc", "onmysayso_voice.transport.types"},
    LK_REL + "silero_gate.py": {"__future__", "functools", "typing", "numpy", "livekit.plugins.silero.onnx_model"},  # an offline model
}


def _imported_names(src: str) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mod = ("." * n.level) + (n.module or "")
            out |= {f"{mod}.{a.name}" for a in n.names} if mod == "livekit" else {mod}
    return out


def livekit_passive_violations(files: dict[str, str]) -> list[str]:
    """Passive LiveKit modules (they wrap a room their caller connected, or are handed a client) may import ONLY what
    PASSIVE_IMPORTS lists (so no wyoming, no livekit.api / livekit.plugins / livekit.agents beyond llm), and may not mention
    ``Room`` or ``connect`` at all (no alias or getattr route to opening a connection)."""
    out = []
    for name, src in files.items():
        if name not in PASSIVE_IMPORTS:
            continue
        tree = ast.parse(src)
        bad = {f"import {m}" for m in _imported_names(src) - PASSIVE_IMPORTS[name]}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                bad |= {f"mentions {a.name}" for a in n.names if a.name in ("Room", "connect")}
            word = n.attr if isinstance(n, ast.Attribute) else n.id if isinstance(n, ast.Name) else None
            if word in ("Room", "connect") or (isinstance(n, ast.Constant) and n.value in ("Room", "connect")):
                bad.add(f"mentions {word or n.value}")
        if bad:
            out.append(f"{name}: {sorted(bad)}")
    return out


MATRIX_CLIENT = LK_REL + "matrix_client.py"
SESSION_CALLS = {"request", "get", "post", "put", "delete", "patch", "head", "options", "ws_connect"}


def matrix_client_door_violations(src: str) -> list[str]:
    """matrix_client.py is path-keyed in EGRESS, so pin what that allows: every outbound request goes through ONE call site,
    ``self._session.request`` inside ``_call``, and ``_call`` checks the target host (the configured homeserver and jwt
    service only) before it, and does not follow redirects."""
    tree = ast.parse(src)
    calls = [(fn.name, n) for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
             for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr in SESSION_CALLS and "_session" in ast.unparse(n.func.value)]
    out = []
    owners = {name for name, _ in calls}
    if len(calls) != 1 or owners != {"_call"}:
        out.append(f"session requests outside the single door: {sorted(owners)} x{len(calls)}")
    call_fn = next((n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "_call"), None)
    body = ast.unparse(call_fn) if call_fn else ""
    if "_check_host(" not in body:
        out.append("_call does not check the target host")
    if "allow_redirects=False" not in body:
        out.append("_call follows redirects")
    return out


def unprivate_route_calls(src: str) -> list[int]:
    bad = []
    for n in ast.walk(ast.parse(src)):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "route"
                and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "router"
                and not any(k.arg == "private" for k in n.keywords)):
            bad.append(n.lineno)
    return bad


def _func(src: str, name: str) -> ast.FunctionDef:
    return next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == name)


def _called(fn: ast.AST) -> set[str]:
    names = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            names.add(n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", ""))
    return names


def fetch_violations(src: str) -> list[str]:
    bad = []
    fetch, get = _called(_func(src, "_fetch_url")), _called(_func(src, "guarded_get"))
    if "guarded_get" not in fetch:
        bad.append("_fetch_url does not call guarded_get")
    if "check_target" not in get:
        bad.append("guarded_get does not call check_target")
    for name, called in (("_fetch_url", fetch), ("guarded_get", get)):
        if called & {"urlopen", "opener", "build_opener"}:
            bad.append(f"{name} uses urlopen")
    return bad


def _is_template_render(call: ast.Call) -> bool:
    """POST /api/template only renders a Jinja template (a read: area lookups); it never calls a service."""
    a = call.args
    return (len(a) > 1 and isinstance(a[0], ast.Constant) and a[0].value == "POST"
            and isinstance(a[1], ast.Constant) and a[1].value == "/api/template")


def _is_media_listing(call: ast.Call) -> bool:
    """POST browse_media?return_response lists a speaker's media browser (a read that Home Assistant only offers as a POST)."""
    a = call.args
    return (len(a) > 1 and isinstance(a[0], ast.Constant) and a[0].value == "POST"
            and isinstance(a[1], ast.Constant) and a[1].value == "/api/services/media_player/browse_media?return_response")


def _is_music_assistant_search(call: ast.Call) -> bool:
    """POST music_assistant/search?return_response searches Music Assistant (a read that HA only offers as a POST)."""
    a = call.args
    return (len(a) > 1 and isinstance(a[0], ast.Constant) and a[0].value == "POST"
            and isinstance(a[1], ast.Constant) and a[1].value == "/api/services/music_assistant/search?return_response")


def _is_todo_get_items(call: ast.Call) -> bool:
    """POST todo/get_items?return_response reads items on a to-do list (a read that HA only offers as a POST)."""
    a = call.args
    return (len(a) > 1 and isinstance(a[0], ast.Constant) and a[0].value == "POST"
            and isinstance(a[1], ast.Constant) and a[1].value == "/api/services/todo/get_items?return_response")


def _is_forecast_read(call: ast.Call) -> bool:
    """POST weather/get_forecasts?return_response answers with a weather entity's forecast (a read that HA only offers as a POST)."""
    a = call.args
    return (len(a) > 1 and isinstance(a[0], ast.Constant) and a[0].value == "POST"
            and isinstance(a[1], ast.Constant) and a[1].value == "/api/services/weather/get_forecasts?return_response")


def _conversation_body_ok(write: ast.Call) -> bool:
    """The request body is a literal dict with exactly the keys text, language and agent_id, and agent_id is the built-in agent's
    literal (never a variable): the guard's check on the agent cannot be bypassed by what is actually sent."""
    body = write.args[2] if len(write.args) > 2 else None
    if not isinstance(body, ast.Dict) or not all(isinstance(k, ast.Constant) for k in body.keys):
        return False
    items = {k.value: v for k, v in zip(body.keys, body.values, strict=True)}
    agent = items.get("agent_id")
    return (set(items) == {"text", "language", "agent_id"} and len(items) == len(body.keys)
            and isinstance(agent, ast.Constant) and agent.value == "conversation.home_assistant")


def _conversation_guarded(fn: ast.FunctionDef, write: ast.Call) -> bool:
    """True when ``fn`` calls check_conversation as a top-level statement BEFORE ``write`` with the two literal constants
    (the exact path and the built-in agent id, never a variable) and ``write`` posts to that same literal path."""
    if len(write.args) < 2 or not (isinstance(write.args[0], ast.Constant) and write.args[0].value == "POST"):
        return False
    if not _conversation_body_ok(write):
        return False
    guards = [st.value for st in fn.body if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)]
    return any(getattr(c.func, "id", getattr(c.func, "attr", "")) == "check_conversation" and len(c.args) == 2
               and all(isinstance(a, ast.Constant) for a in c.args)
               and c.args[0].value == "/api/conversation/process" == getattr(write.args[1], "value", None)
               and c.args[1].value == "conversation.home_assistant" and c.lineno < write.lineno for c in guards)


def _announce_guarded(fn: ast.FunctionDef, write: ast.Call) -> bool:
    """True when ``fn`` calls check_announce on the very path expression ``write`` sends to, as a top-level statement
    of the function (not inside a branch or loop, which may not run) on an earlier line."""
    if len(write.args) < 2:
        return False
    path = ast.dump(write.args[1])
    guards = [st.value for st in fn.body if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)]
    return any(getattr(c.func, "id", getattr(c.func, "attr", "")) in ("check_announce", "check_media", "check_todo")
               and len(c.args) == 1 and ast.dump(c.args[0]) == path and c.lineno < write.lineno for c in guards)


def ha_write_violations(files: dict[str, str]) -> list[str]:
    bad = []
    for n in ast.walk(ast.parse(files["ha.py"])):
        if isinstance(n, ast.FunctionDef) and n.name != "_req":
            writes = [c for c in ast.walk(n) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "_req"
                      and not (c.args and isinstance(c.args[0], ast.Constant) and c.args[0].value == "GET")
                      and not (n.name in ("area_lights", "light_areas", "music_assistant_entry") and _is_template_render(c))
                      and not (n.name == "browse_media" and _is_media_listing(c))
                      and not (n.name == "music_assistant_search" and _is_music_assistant_search(c))
                      and not (n.name == "weather_forecast" and _is_forecast_read(c))
                      and not (n.name == "todo_get_items" and _is_todo_get_items(c))]
            # check_allowed guards a light call by name; check_announce must be called on the exact path written, first.
            if writes and "check_allowed" not in _called(n) and not all(
                    _announce_guarded(n, w) or _conversation_guarded(n, w) for w in writes):
                bad.append(f"ha.py:{n.name} writes without check_allowed")
    bad += [f"{name} calls HA _req" for name, src in files.items() if name != "ha.py" and "_req" in _called(ast.parse(src))]
    return bad


PATCH_ARGS = {"-p", "-u", "--patch"}
SHELL_GIT_DIFF = re.compile(r"\bgit\b(?:\s+-[cC]\s+\S+|\s+--[\w-]+(?:=\S+)?|\s+-[abd-zABD-Z0-9_][\w-]*(?:=\S+)?)*\s+(?:diff|show)\b"
                            r"|\bgit\b(?:\s+-[cC]\s+\S+|\s+--[\w-]+(?:=\S+)?|\s+-[abd-zABD-Z0-9_][\w-]*(?:=\S+)?)*\s+log\b[^|;&\n]*\s(?:-p|-u|--patch)\b")


def _argv_is_patch(argv: list[str]) -> bool:
    if not argv or argv[0] != "git":
        return False
    sub = next((a for a in argv[1:] if not a.startswith("-")), "")
    return sub in ("diff", "show") or (sub == "log" and bool(PATCH_ARGS & set(argv)))


def ext_diff_violations(path: str, src: str) -> list[str]:
    """Lines that run a patch-producing git command without --no-ext-diff."""
    bad = set()
    if path.endswith(".py"):
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, (ast.List, ast.Tuple)):
                argv = [e.value for e in n.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                if _argv_is_patch(argv) and "--no-ext-diff" not in argv:
                    bad.add(n.lineno)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                if SHELL_GIT_DIFF.search(n.value) and "--no-ext-diff" not in n.value:
                    bad.add(n.lineno)
    else:
        for i, line in enumerate(src.splitlines(), 1):
            code = line.split("#", 1)[0] if path.endswith(".sh") or "/" not in path else line
            if SHELL_GIT_DIFF.search(code) and "--no-ext-diff" not in code:
                bad.add(i)
    return [f"{path}:{n}" for n in sorted(bad)]


def ext_diff_files() -> dict[str, str]:
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    keep = [p for p in tracked if p.endswith((".py", ".sh", ".js", ".mjs")) or p.startswith("scripts/")
            or (p.startswith(".github/workflows/") and p.endswith((".yml", ".yaml")))]
    return {p: (ROOT / p).read_text() for p in keep if (ROOT / p).is_file()}


# ------------------------------------------------------------------ the real tree passes


def test_a_core_test_file_collects_without_its_neighbours():
    # This one imports `household` and does not add core-py to the path itself; the impacted runner may run it first or alone.
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "core-py/tests/test_attested_ceiling.py"],
        cwd=ROOT, capture_output=True, text=True, timeout=60, check=False,
    )
    assert run.returncode == 0, run.stdout[-2000:]


def test_git_patch_commands_disable_external_diff():
    assert [v for p, s in ext_diff_files().items() for v in ext_diff_violations(p, s)] == []


def test_only_egress_modules_open_connections():
    assert egress_violations(sources()) == []
    assert livekit_agent_violations(sources()) == []
    assert livekit_passive_violations(sources()) == []
    assert matrix_client_door_violations(sources()[MATRIX_CLIENT]) == []


def test_every_router_route_call_passes_privacy():
    assert {n: b for n, s in sources().items() if (b := unprivate_route_calls(s))} == {}


def test_fetch_url_goes_through_guarded_get():
    assert fetch_violations(sources()["tools.py"]) == []


def test_ha_writes_go_through_the_allowlist():
    assert ha_write_violations(sources()) == []


# ------------------------------------------------------------------ seeded violations fail


def test_seeded_network_import_outside_egress_is_caught():
    files = sources() | {"pipeline.py": sources()["pipeline.py"] + "\nimport urllib.request\n",
                         "logic.py": "from socket import create_connection\n", "x.py": "import httpx\n"}
    assert {v.split(":")[0] for v in egress_violations(files)} == {"pipeline.py", "logic.py", "x.py"}


def test_seeded_azure_clients_require_an_exact_egress_exemption():
    for source in ("import azure.storage.blob", "from azure.identity import DefaultAzureCredential"):
        assert egress_violations({"other.py": source})
        assert not egress_violations({"libs/onmysayso-memory/src/onmysayso_memory/storage_azure.py": source})


def test_every_household_module_is_scanned_for_egress():
    files = sources()
    modules = sorted(p.relative_to(ROOT).as_posix() for p in CORE_PY.rglob("*.py"))
    assert "core-py/household/llm.py" in modules
    for module in modules:
        assert module in files
        if module != "core-py/household/llm.py":
            assert egress_violations({module: files[module] + "\nimport socket\n"}), module


def test_network_clients_are_exempt_by_exact_path():
    for path in ("libs/onmysayso-tools/src/onmysayso_tools/mcp.py", "core-py/household/llm.py", CL_REL + "core_brain.py",
                 "libs/onmysayso-memory/src/onmysayso_memory/honcho.py",
                 "libs/onmysayso-memory/src/onmysayso_memory/storage_azure.py"):
        assert path in EGRESS
        assert not egress_violations({path: "import socket"})
        assert egress_violations({"other/" + path: "import socket"})


def test_seeded_websockets_client_and_asyncio_connection_are_caught():
    files = sources() | {"a.py": "from websockets.asyncio.client import connect\n",
                         "b.py": "import asyncio\nasync def f():\n    await asyncio.open_connection('h', 1)\n",
                         "c.py": "import websockets\n", "d.py": "async def f(loop):\n    await loop.create_connection(P, 'h')\n",
                         "ok.py": "import asyncio\nasync def f():\n    await asyncio.start_server(h, '127.0.0.1', 0)\n"}
    assert {v.split(":")[0] for v in egress_violations(files)} == {"a.py", "b.py", "c.py", "d.py"}


def core_llm_problems(files: dict[str, str]) -> list[str]:
    """The Python core's LLM client may use only stdlib HTTP/socket/ssl; every other household module has no egress."""
    out = [f"{k}: {sorted(m)}" for k, v in files.items() if k.startswith(CORE_PY_PREFIX) and k != CORE_LLM
           and (m := net_imports(v) | net_calls(v))]
    out += [f"{CORE_LLM}: {sorted(m)}"
            for m in [(net_imports(files[CORE_LLM]) - CORE_LLM_ALLOWED_IMPORTS) | net_calls(files[CORE_LLM])] if m]
    return out


def test_the_core_llm_client_is_scanned_and_uses_only_stdlib_http():
    src = sources()
    assert CORE_LLM in src
    assert net_imports(src[CORE_LLM]) == CORE_LLM_ALLOWED_IMPORTS
    assert core_llm_problems(src) == []


def test_seeded_core_llm_violations_are_caught():
    src = sources()
    for bad in ("import requests\n", "import httpx\n", "import urllib.request\n", "import websockets\n",
                "import asyncio\nasync def _bad():\n    await asyncio.open_connection('h', 1)\n",
                "def _bad():\n    return socket.getaddrinfo('h', 80)\n"):
        assert core_llm_problems(src | {CORE_LLM: src[CORE_LLM] + "\n" + bad}) != [], bad
    assert core_llm_problems(src | {CORE_PY_PREFIX + "tools.py": "import urllib.request\n"}) != []
    assert egress_violations({CORE_PY_PREFIX + "other.py": "import socket\n", "llm.py": "import socket\n"}) != []


def test_the_web_client_is_scanned_and_listens_only():
    assert "server.py" in sources() and "mock_brain.py" in sources()
    assert egress_violations({k: v for k, v in sources().items() if k in ("server.py", "devices.py", "mock_brain.py")}) == []


def test_only_one_module_of_the_core_reaches_the_speech_servers():
    speaks = re.compile(r"\bwyoming\b|\bwyoming_client\b")
    src = sources()
    assert [n for n, text in src.items() if n.startswith(CORE_PY_PREFIX) and speaks.search(text)] == [CORE_PY_PREFIX + "web_voice.py"]
    assert not speaks.search(src["server.py"])  # the web client is handed its ears and voice


def test_the_chatterbox_tts_server_is_scanned_and_listens_only():
    src = sources()
    assert CHATTERBOX_SERVER in src and CHATTERBOX_SERVER not in EGRESS
    assert egress_violations({CHATTERBOX_SERVER: src[CHATTERBOX_SERVER]}) == []
    seeded = {CHATTERBOX_SERVER: src[CHATTERBOX_SERVER] + "\nimport httpx\nimport socket\n"}
    assert egress_violations(seeded), "a network import in the Chatterbox server must be caught"


def test_the_speech_to_text_server_is_scanned_and_listens_only():
    src = sources()
    assert STT_SERVER in src and STT_SERVER not in EGRESS
    assert egress_violations({STT_SERVER: src[STT_SERVER]}) == []
    assert egress_violations({STT_SERVER: src[STT_SERVER] + "\nimport httpx\n"})


def test_the_admin_side_is_scanned_and_listens_only():
    admin = {k: v for k, v in sources().items() if k.startswith(ADMIN_REL)}
    assert {ADMIN_REL + n for n in ("server.py", "mcp.py", "live.py", "operations/models.py")} <= set(admin)
    assert not set(admin) & EGRESS and egress_violations(admin) == []
    for name in ("mcp.py", "operations/settings.py"):
        assert egress_violations({ADMIN_REL + name: admin[ADMIN_REL + name] + "\nimport urllib.request\n"}), "a way out of the admin side must be caught"


def test_the_core_does_not_know_the_admin_side():
    """The page and the API may change at will: nothing of the core, a library or a satellite imports them."""
    knows = re.compile(r"^\s*(?:from|import)\s+household_admin\b", re.M)
    assert [n for n, src in sources().items() if not n.startswith(ADMIN_REL) and knows.search(src)] == []
    assert knows.search("    from household_admin.engine import Engine\n")


def test_the_ha_voice_shim_is_scanned_and_only_its_server_connects():
    src = sources()
    assert SHIM_SERVER in src and "allowlist.py" in src and "translate.py" in src
    assert "hermes.py" in src
    assert egress_violations({k: v for k, v in src.items() if k in (SHIM_SERVER, "allowlist.py", "translate.py", "hermes.py")}) == []
    seeded = {"allowlist.py": src["allowlist.py"] + "\nimport urllib.request\n"}
    assert egress_violations(seeded), "a network import in the shim's allowlist module must be caught"
    seeded = {"hermes.py": src["hermes.py"] + "\nimport socket\n"}
    assert egress_violations(seeded), "a network import in the Hermes module must be caught (only server.py connects)"


def test_the_livekit_agent_is_scanned_by_exact_path_and_only_reviewed_modules_connect():
    src = sources()
    assert LK_CONNECT <= set(src)
    assert {LK_REL + "config.py", LK_REL + "token.py", LK_REL + "encryption.py"} <= set(src)
    assert "config.py" not in src and "token.py" not in src  # never keyed by bare name
    assert not (LK_CONNECT | LK_PROTOCOL) & EGRESS


def test_seeded_network_code_in_the_livekit_agent_is_caught():
    src = sources()
    config, token = src[LK_REL + "config.py"], src[LK_REL + "token.py"]
    assert egress_violations({LK_REL + "config.py": config + "\nimport httpx\n"})
    assert egress_violations({LK_REL + "token.py": token + "\nimport socket\n"})
    # a bare-name look-alike of an exempt module is not exempt, and an exempt path elsewhere does not exempt this one
    assert egress_violations({"room_probe.py": "import httpx\n", "wyoming_stt.py": "import httpx\n"}) != []
    # the four connecting modules are NOT exempt from the generic scan
    for mod in sorted(LK_CONNECT):
        for body in ("import httpx\n", "import requests\n", "import urllib.request\n",
                     "import asyncio\nasync def f():\n    await asyncio.open_connection('h', 1)\n"):
            assert egress_violations({mod: body}), (mod, body)


def test_seeded_livekit_and_wyoming_use_in_unreviewed_modules_is_caught():
    src = sources()
    assert livekit_agent_violations({LK_REL + "config.py": src[LK_REL + "config.py"] + "\nfrom livekit import rtc\n"}) \
        == [f"{LK_REL}config.py: ['livekit']"]
    files = {LK_REL + "new_client.py": "from wyoming.client import AsyncTcpClient\n",
             LK_REL + "other.py": "import livekit.rtc\n"}
    assert len(livekit_agent_violations(files)) == 2
    assert livekit_agent_violations({LK_REL + "room_probe.py": "from livekit import rtc\n"}) == []
    assert livekit_agent_violations({CL_REL + "settings.py": "from wyoming.client import AsyncTcpClient\n"}) != []
    assert CL_CONNECT <= set(src) and not CL_CONNECT & EGRESS


def test_seeded_connections_in_the_local_satellite_are_caught():
    src = sources()
    ours = {n for n in src if n.startswith(SAT_REL)}
    assert {SAT_REL + n for n in ("echo.py", "session.py", "audio_io.py", "mic_gate.py")} <= ours and not ours & EGRESS
    assert egress_violations({SAT_REL + "session.py": src[SAT_REL + "session.py"] + "\nimport aiohttp\n"})
    assert livekit_agent_violations({SAT_REL + "transport.py": src[SAT_REL + "transport.py"] + "\nfrom livekit import rtc\n"})
    assert livekit_passive_violations({SAT_REL + "echo.py": src[SAT_REL + "echo.py"] + "\nx = rtc.Room()\n"})


def test_seeded_imports_connections_and_aliases_in_a_passive_livekit_module_are_caught():
    src = sources()
    t, b = LK_REL + "lk_transport.py", LK_REL + "brain.py"
    assert livekit_passive_violations({t: src[t], b: src[b]}) == []

    def seeded(path, extra):
        return livekit_passive_violations({path: src[path] + "\n" + extra})
    assert seeded(t, "from wyoming.client import AsyncTcpClient") == [f"{t}: ['import wyoming.client']"]
    assert seeded(t, "import aiohttp") == [f"{t}: ['import aiohttp']"]
    assert seeded(t, "from livekit import api") == [f"{t}: ['import livekit.api']"]
    assert seeded(b, "from livekit.plugins import openai") == [f"{b}: ['import livekit.plugins']"]
    assert seeded(t, "from livekit.rtc import Room as R") == [f"{t}: ['mentions Room']"]
    assert seeded(t, "x = getattr(rtc, 'Room')()") == [f"{t}: ['mentions Room']"]
    assert seeded(b, "async def go(r):\n    await r.connect('u', 't')") == [f"{b}: ['mentions connect']"]
    assert livekit_passive_violations({LK_REL + "room_agent.py": "import wyoming\nx.connect()\n"}) == []  # not passive


def test_seeded_extra_door_or_missing_host_check_in_the_matrix_client_is_caught():
    src = sources()[MATRIX_CLIENT]
    assert matrix_client_door_violations(src) == []
    extra = src + "\n\nasync def sneaky(self, u):\n    return await self._session.get(u)\n"
    assert any("outside the single door" in v for v in matrix_client_door_violations(extra))
    assert matrix_client_door_violations(src.replace("self._check_host(url)", "pass")) == ["_call does not check the target host"]
    assert matrix_client_door_violations(src.replace("allow_redirects=False", "allow_redirects=True")) == ["_call follows redirects"]


def test_seeded_route_without_privacy_is_caught():
    src = sources()["pipeline.py"].replace("route(t.command, private=local_only)", "route(t.command)")
    assert unprivate_route_calls(src)


def test_seeded_fetch_bypass_is_caught():
    src = sources()["tools.py"].replace("raw, ctype = guarded_get(url, c)", "raw, ctype = c.opener(url).read(), ''")
    assert fetch_violations(src) == ["_fetch_url does not call guarded_get", "_fetch_url uses urlopen"]


def test_seeded_ha_write_without_allowlist_is_caught():
    files = sources()
    files["ha.py"] += "\n\ndef sneaky(self, e):\n    return self._req('POST', '/api/services/lock/unlock', {})\n"
    files["agent.py"] += "\n\ndef also(ha):\n    ha._req('GET', '/api/states')\n"
    assert ha_write_violations(files) == ["ha.py:sneaky writes without check_allowed", "agent.py calls HA _req"]


def test_seeded_external_diff_use_is_caught():
    g = "git"  # built here so this file's own text never matches
    assert ext_diff_violations("x.py", f"import subprocess\nsubprocess.run(['{g}', 'diff', 'A', 'B'])\n") == ["x.py:2"]
    assert ext_diff_violations("x.py", f"subprocess.run(['{g}', 'log', '-p', 'A..B'])\n") == ["x.py:1"]
    assert ext_diff_violations("x.py", f"os.system('{g} -C repo show HEAD > p')\n") == ["x.py:1"]
    assert ext_diff_violations("a.sh", f"{g} diff A B > seed.patch\n{g} log -p -1\n") == ["a.sh:1", "a.sh:2"]
    assert ext_diff_violations(".github/workflows/ci.yml", f"      - run: {g} diff --stat A B\n") \
        == [".github/workflows/ci.yml:1"]


def test_empty_external_diff_env_is_not_an_escape():
    g = "git"
    assert ext_diff_violations("a.sh", f"export GIT_EXTERNAL_DIFF=\n{g} diff A B\n") == ["a.sh:2"]


def test_no_ext_diff_passes():
    g = "git"
    assert ext_diff_violations("x.py", f"subprocess.run(['{g}', 'diff', '--no-ext-diff', 'A'])\n") == []
    assert ext_diff_violations("x.py", f"subprocess.run(['{g}', 'log', '--format=%s', 'A..B'])\n") == []
    assert ext_diff_violations("a.sh", f"{g} diff --no-ext-diff A B\n{g} log --oneline\n") == []


# ------------------------------------------------------------------ experiments (spikes/)

# Paths allowed to import spikes outside spikes/: none.
SPIKE_IMPORT_BASELINE: tuple[str, ...] = ()


def imports_spikes(src: str) -> bool:
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] == "spikes" for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module.split(".")[0] == "spikes":
            return True
    return False


def spike_importers(files: dict[str, str]) -> list[str]:
    return sorted(p for p, s in files.items() if not p.startswith("spikes/") and imports_spikes(s))


def tracked_py() -> dict[str, str]:
    tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True)
    return {p: (ROOT / p).read_text() for p in tracked.stdout.split() if (ROOT / p).is_file()}


def test_nothing_outside_spikes_imports_spikes():
    assert [p for p in spike_importers(tracked_py()) if not p.startswith(SPIKE_IMPORT_BASELINE)] == []


def test_seeded_spike_import_is_caught():
    files = {"libs/a/x.py": "def f():\n    from spikes.results import record\n", "apps/b.py": "import spikes\n",
             "spikes/models/y.py": "from spikes.results import record\n", "libs/a/z.py": "from onmysayso_x import s\n"}
    assert spike_importers(files) == ["apps/b.py", "libs/a/x.py"]


def test_template_render_is_the_only_unvetted_non_get_ha_call():
    files = dict(sources())
    assert ha_write_violations(files) == []  # area_lights: POST /api/template renders a read-only template
    files["ha.py"] += "\n\ndef sneaky(self):\n    return self._req('POST', '/api/template/../services/lock/unlock', {})\n"
    assert ha_write_violations(files) == ["ha.py:sneaky writes without check_allowed"]
    files["ha.py"] = sources()["ha.py"] + "\n\ndef other(self):\n    return self._req('POST', '/api/template', {})\n"
    assert ha_write_violations(files) == ["ha.py:other writes without check_allowed"]  # only area_lights is exempt


def test_only_browse_media_may_post_the_media_listing():
    path = "/api/services/media_player/browse_media?return_response"
    files = dict(sources())
    files["ha.py"] += f"\n\ndef other(self):\n    return self._req('POST', '{path}', {{}})\n"
    assert ha_write_violations(files) == ["ha.py:other writes without check_allowed"]
    files["ha.py"] = sources()["ha.py"].replace(path, "/api/services/media_player/play_media")
    assert ha_write_violations(files) == ["ha.py:browse_media writes without check_allowed"]


def test_only_music_assistant_search_may_post_search():
    path = "/api/services/music_assistant/search?return_response"
    files = dict(sources())
    files["ha.py"] += f"\n\ndef other(self):\n    return self._req('POST', '{path}', {{}})\n"
    assert ha_write_violations(files) == ["ha.py:other writes without check_allowed"]
    files["ha.py"] = sources()["ha.py"].replace(path, "/api/services/music_assistant/play_media")
    assert ha_write_violations(files) == ["ha.py:music_assistant_search writes without check_allowed"]


def test_only_todo_get_items_may_post_todo_read():
    path = "/api/services/todo/get_items?return_response"
    files = dict(sources())
    files["ha.py"] += f"\n\ndef other(self):\n    return self._req('POST', '{path}', {{}})\n"
    assert ha_write_violations(files) == ["ha.py:other writes without check_allowed"]
    files["ha.py"] = sources()["ha.py"].replace(path, "/api/services/todo/remove_item")
    assert ha_write_violations(files) == ["ha.py:todo_get_items writes without check_allowed"]


def test_only_weather_forecast_may_post_for_a_forecast_and_checks_the_entity_first():
    path = "/api/services/weather/get_forecasts?return_response"
    files = dict(sources())
    files["ha.py"] += f"\n\ndef other(self):\n    return self._req('POST', '{path}', {{}})\n"
    assert ha_write_violations(files) == ["ha.py:other writes without check_allowed"]
    files["ha.py"] = sources()["ha.py"].replace(path, "/api/services/lock/unlock")
    assert ha_write_violations(files) == ["ha.py:weather_forecast writes without check_allowed"]
    fn = next(n for n in ast.walk(ast.parse(sources()["ha.py"])) if isinstance(n, ast.FunctionDef) and n.name == "weather_forecast")
    first = next(st for st in fn.body if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant)))
    assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Call) and getattr(first.value.func, "id", "") == "check_forecast"


def test_check_announce_must_guard_the_exact_path_written_before_the_write():
    base = sources()["ha.py"]
    assert ha_write_violations({**sources(), "ha.py": base}) == []  # _announce: check_announce(path) then _req(path)
    other_path = ("\n\ndef sneaky(self):\n    check_announce('/api/services/notify/x')\n"
                  "    return self._req('POST', '/api/services/lock/unlock', {})\n")
    after = ("\n\ndef late(self, path):\n    self._req('POST', path, {})\n    check_announce(path)\n")
    unguarded = "\n\ndef bare(self, path):\n    return self._req('POST', path, {})\n"
    ok = "\n\ndef fine(self, path):\n    check_announce(path)\n    return self._req('POST', path, {})\n"
    for src, name in ((other_path, "sneaky"), (after, "late"), (unguarded, "bare")):
        assert ha_write_violations({**sources(), "ha.py": base + src}) == [f"ha.py:{name} writes without check_allowed"]
    assert ha_write_violations({**sources(), "ha.py": base + ok}) == []


MEDIA_SERVICES_REVIEWED = frozenset({
    "media_player/media_pause", "media_player/media_play", "media_player/media_stop", "media_player/media_next_track",
    "media_player/media_previous_track", "media_player/volume_set", "media_player/media_seek", "media_player/play_media",
    "media_player/repeat_set", "media_player/shuffle_set", "music_assistant/play_media"})


def test_the_closed_list_of_media_services_is_exactly_the_reviewed_one(monkeypatch):
    """Widening it (a cover, a switch, a lock) is a security decision: change the literal above in the same commit."""
    monkeypatch.syspath_prepend(str(ROOT / "libs" / "onmysayso-tools" / "src"))
    from onmysayso_tools.ha import MEDIA_SERVICES, AllowlistError, check_media

    assert MEDIA_SERVICES == MEDIA_SERVICES_REVIEWED
    for service in MEDIA_SERVICES:
        check_media(f"/api/services/{service}")
    for service in ("cover/open_cover", "switch/turn_on", "light/turn_on", "lock/unlock", "script/turn_on",
                    "homeassistant/restart", "media_player/turn_off", "notify/notify"):
        try:
            check_media(f"/api/services/{service}")
        except AllowlistError:
            continue
        raise AssertionError(f"{service} must not be a media service")
    fn = next(n for n in ast.walk(ast.parse(sources()["ha.py"])) if isinstance(n, ast.FunctionDef) and n.name == "check_media")
    assert any(isinstance(n, ast.Raise) for n in ast.walk(fn)) and "MEDIA_SERVICES" in {
        getattr(n, "id", "") for n in ast.walk(fn)}, "check_media must still refuse what is not on the list"


def test_the_recipe_tool_talks_to_exactly_one_reviewed_host_and_opens_no_connection_itself(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "libs" / "onmysayso-tools" / "src"))
    from onmysayso_tools.recipes import HOST

    assert HOST == "https://www.themealdb.com/api/json/v1"  # where a dish name goes: change only with a review
    files = sources()  # it uses the injected opener, so it is held to the egress rule like any other module
    assert egress_violations(files) == []
    assert egress_violations({**files, "recipes.py": files["recipes.py"] + "\nimport urllib.request\nurllib.request.urlopen('http://x')\n"})


def open_meteo_violations(tools_src: str) -> list[str]:
    bad: list[str] = []
    fetch_fn = _func(tools_src, "_open_meteo_fetch")
    fetch_called = _called(fetch_fn)
    if "check_open_meteo_url" not in fetch_called:
        bad.append("_open_meteo_fetch does not call check_open_meteo_url")
    if "urlopen" in fetch_called:
        bad.append("_open_meteo_fetch calls urlopen directly")
    if "no_redirect_open" not in {getattr(n, "id", "") for n in ast.walk(fetch_fn)}:
        bad.append("_open_meteo_fetch does not default to no_redirect_open")
    weather_fn = _func(tools_src, "_weather")
    answer_fn = next((n for n in ast.walk(weather_fn) if isinstance(n, ast.FunctionDef) and n.name == "answer_open_meteo"), None)
    if answer_fn is None:
        bad.append("_weather missing answer_open_meteo")
    else:
        body_attrs = {n.attr for n in ast.walk(answer_fn) if isinstance(n, ast.Attribute)}
        if "private" not in body_attrs:
            bad.append("answer_open_meteo does not check private before Open-Meteo egress")
        if not any(isinstance(st, ast.If) and "private" in ast.unparse(st.test) for st in answer_fn.body):
            bad.append("answer_open_meteo private guard is not a top-level statement")
    return bad


def test_open_meteo_talks_to_exactly_one_reviewed_host_and_enforces_checks(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "libs" / "onmysayso-tools" / "src"))
    from onmysayso_tools.weather_skill import OPEN_METEO_HOST, OPEN_METEO_PATH, OPEN_METEO_URL

    assert OPEN_METEO_HOST == "api.open-meteo.com"
    assert OPEN_METEO_PATH == "/v1/forecast"
    assert OPEN_METEO_URL == "https://api.open-meteo.com/v1/forecast"
    files = sources()
    assert egress_violations(files) == []
    assert egress_violations({**files, "weather_skill.py": files["weather_skill.py"] + "\nimport urllib.request\n"})
    assert open_meteo_violations(files["tools.py"]) == []
    assert open_meteo_violations(files["tools.py"].replace("check_open_meteo_url(url)", "pass", 1))
    assert open_meteo_violations(files["tools.py"].replace("no_redirect_open if", "urllib.request.urlopen if", 1))
    assert open_meteo_violations(files["tools.py"].replace("if c.private:", "if False:", 1))


def test_a_media_write_needs_check_media_on_the_exact_path_before_it():
    base = sources()["ha.py"]
    assert ha_write_violations({**sources(), "ha.py": base}) == []  # media_call: check_media(path) then _req(path)
    unguarded = "\n\ndef sneaky_media(self, service):\n    path = f'/api/services/{service}'\n    return self._req('POST', path, {})\n"
    other = "\n\ndef wrong_path(self, service):\n    check_media('/api/services/media_player/media_play')\n    return self._req('POST', service, {})\n"
    ok = "\n\ndef media_ok(self, path):\n    check_media(path)\n    return self._req('POST', path, {})\n"
    for src, name in ((unguarded, "sneaky_media"), (other, "wrong_path")):
        assert ha_write_violations({**sources(), "ha.py": base + src}) == [f"ha.py:{name} writes without check_allowed"]
    assert ha_write_violations({**sources(), "ha.py": base + ok}) == []


TODO_SERVICES_REVIEWED = frozenset({"todo/add_item", "todo/update_item", "todo/remove_item"})


def test_the_closed_list_of_todo_services_is_exactly_the_reviewed_one(monkeypatch):
    """Widening it beyond add/update/remove on todo is a security decision: update the literal above in the same commit."""
    monkeypatch.syspath_prepend(str(ROOT / "libs" / "onmysayso-tools" / "src"))
    from onmysayso_tools.ha import TODO_SERVICES, AllowlistError, check_todo

    assert TODO_SERVICES == TODO_SERVICES_REVIEWED
    for service in TODO_SERVICES:
        check_todo(f"/api/services/{service}")
    for service in ("todo/remove_completed_items", "light/turn_on", "lock/unlock", "script/turn_on",
                    "homeassistant/restart", "notify/notify", "media_player/media_play"):
        try:
            check_todo(f"/api/services/{service}")
        except AllowlistError:
            continue
        raise AssertionError(f"{service} must not be a todo service")
    fn = next(n for n in ast.walk(ast.parse(sources()["ha.py"])) if isinstance(n, ast.FunctionDef) and n.name == "check_todo")
    assert any(isinstance(n, ast.Raise) for n in ast.walk(fn)) and "TODO_SERVICES" in {
        getattr(n, "id", "") for n in ast.walk(fn)}, "check_todo must still refuse what is not on the list"


def test_a_todo_write_needs_check_todo_on_the_exact_path_before_it():
    base = sources()["ha.py"]
    assert ha_write_violations({**sources(), "ha.py": base}) == []
    unguarded = "\n\ndef sneaky_todo(self, service):\n    path = f'/api/services/{service}'\n    return self._req('POST', path, {})\n"
    other = "\n\ndef wrong_todo_path(self, service):\n    check_todo('/api/services/todo/add_item')\n    return self._req('POST', service, {})\n"
    ok = "\n\ndef todo_ok(self, path):\n    check_todo(path)\n    return self._req('POST', path, {})\n"
    for src, name in ((unguarded, "sneaky_todo"), (other, "wrong_todo_path")):
        assert ha_write_violations({**sources(), "ha.py": base + src}) == [f"ha.py:{name} writes without check_allowed"]
    assert ha_write_violations({**sources(), "ha.py": base + ok}) == []


def test_every_write_in_a_function_needs_its_own_unconditional_guard():
    base = sources()["ha.py"]
    two = ("\n\ndef two(self, path, other):\n    check_announce(path)\n    self._req('POST', path, {})\n"
           "    return self._req('POST', other, {})\n")  # only the first write is guarded: all(), not any()
    branch = ("\n\ndef maybe(self, path, ok):\n    if ok:\n        check_announce(path)\n"
              "    return self._req('POST', path, {})\n")  # the guard may not run
    loop = "\n\ndef looped(self, path):\n    for _ in []:\n        check_announce(path)\n    return self._req('POST', path, {})\n"
    both = ("\n\ndef both(self, path, other):\n    check_announce(path)\n    check_announce(other)\n"
            "    self._req('POST', path, {})\n    return self._req('POST', other, {})\n")
    for src, name in ((two, "two"), (branch, "maybe"), (loop, "looped")):
        assert ha_write_violations({**sources(), "ha.py": base + src}) == [f"ha.py:{name} writes without check_allowed"]
    assert ha_write_violations({**sources(), "ha.py": base + both}) == []


INFRA_PROBES = "libs/onmysayso-infra/src/onmysayso_infra/probes.py"


def test_the_doctor_probes_are_exempt_by_exact_path_only():
    assert INFRA_PROBES in sources() and INFRA_PROBES in EGRESS and "probes.py" not in EGRESS
    other = "libs/onmysayso-infra/src/onmysayso_infra/other.py"
    files = sources() | {"probes.py": "import socket\n", other: "import socket\nimport http.client\n"}
    assert {v.split(":")[0] for v in egress_violations(files)} == {"probes.py", other}


def test_the_ssh_transport_is_the_only_other_infra_module_exempt_and_by_exact_path():
    ssh = "libs/onmysayso-infra/src/onmysayso_infra/ssh_transport.py"
    assert ssh in sources() and ssh in EGRESS and "ssh_transport.py" not in EGRESS
    targets = "libs/onmysayso-infra/src/onmysayso_infra/targets.py"
    files = sources() | {"ssh_transport.py": "import socket\n", targets: "import socket\n"}
    assert {v.split(":")[0] for v in egress_violations(files)} >= {"ssh_transport.py", targets}


def test_books_place_is_exempt_by_exact_path_only():
    place = "libs/onmysayso-books/src/onmysayso_books/place.py"
    assert place in sources() and place in EGRESS and "place.py" not in EGRESS
    other = "libs/onmysayso-books/src/onmysayso_books/other.py"
    files = sources() | {"place.py": "import http.client\n", other: "import http.client\n"}
    assert {v.split(":")[0] for v in egress_violations(files)} >= {"place.py", other}


# ------------------------------------------------------------------ authority is typed, passed and reachable
# Why: an AI-written change and its AI reviewers once shipped: authority as ``TurnAccess | None = None``
# (None read as "no restrictions", so a tool-result follow-up ran unrestricted), a directive gate that was written
# and never called, and fuzzy name matching on a path that carries authority. Each rule has seeded violations below.
# A known violation is allowlisted with the issue that tracks it and an exact count: a new one, a grown count or a
# fixed one (count too high) fails, so an allowlist can only shrink.

KNOWN_ISSUES = {"#1": "authority typing and unwired gates found by the architecture rules"}
AUTHORITY_ISSUE = "#1"
SRC_RE = re.compile(r"^(libs/[^/]+|apps/[^/]+)/src/")
AUTHORITY_PARAMS = {"access", "tier"}
SPEAKERID = "libs/onmysayso-voice/src/onmysayso_voice/speakerid/"
SHIM_IDENTITY = "apps/ha-voice-shim/src/ha_voice_shim/identity.py"
# Modules that decide or enforce a turn's authority: the policy gate and the identity modules.
GATE_MODULES = (SPEAKERID + "gate.py", SPEAKERID + "access.py", SPEAKERID + "context.py", SPEAKERID + "ledger.py",
                SPEAKERID + "policy.py", SHIM_IDENTITY)
FUZZY_LIBS = {"difflib", "rapidfuzz", "thefuzz", "fuzzywuzzy", "Levenshtein", "jellyfish"}
# Where a tool, skill, LLM or memory call is made on behalf of a turn: any ``.run`` or memory call here is checked.
DISPATCH_SCOPE = ("apps/ha-voice-shim/src/", "libs/onmysayso-tools/src/")
NOT_DISPATCH_RECEIVERS = {"asyncio", "subprocess", "uvicorn", "os", "re", "threading", "loop"}  # not a turn's tools or memory events


def source_files(files: dict[str, str]) -> dict[str, str]:
    """Production source only: ``src/`` of a lib or app (never tests, spikes or checks)."""
    return {p: s for p, s in files.items() if SRC_RE.match(p)}


def walk_scoped(node: ast.AST, scope: str = ""):
    """(node, qualified name of the innermost def or class containing it); a def contains its args and body."""
    yield node, scope
    inner = scope
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        inner = f"{scope}.{node.name}" if scope else node.name
    for child in ast.iter_child_nodes(node):
        yield from walk_scoped(child, inner)


def _names(node: ast.AST) -> set[str]:
    """Every name in an annotation, including inside a quoted forward reference."""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Constant) and n.value is None:
            out.add("None")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            try:
                out |= _names(ast.parse(n.value, mode="eval"))
            except SyntaxError:
                pass
    return out


def _loose(annotation: ast.AST | None) -> str:
    names = _names(annotation) if annotation is not None else set()
    loose = names & {"None", "Any", "Optional"}
    return "/".join(sorted(loose)) if "TurnAccess" in names and loose else ""


def optional_authority_violations(files: dict[str, str]) -> list[str]:
    """Authority is never Optional and never defaulted: no ``TurnAccess`` annotated together with None, Any or
    Optional, and no parameter (or dataclass field) named ``access`` or ``tier`` that has a default. One entry per
    occurrence, keyed ``path:function-or-class:name: what`` (a repeat is listed again, so counts matter)."""
    bad = []
    for path, src in sorted(source_files(files).items()):
        for n, scope in walk_scoped(ast.parse(src)):
            here = scope or "<module>"
            if isinstance(n, ast.arg) and (loose := _loose(n.annotation)):
                bad.append(f"{path}:{here}:{n.arg}: annotated TurnAccess with {loose}")
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                if loose := _loose(n.annotation):
                    bad.append(f"{path}:{here}:{n.target.id}: annotated TurnAccess with {loose}")
                if isinstance(n.target, ast.Name) and n.target.id in AUTHORITY_PARAMS and n.value is not None:
                    bad.append(f"{path}:{here}:{n.target.id}: field has a default")
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{scope}.{n.name}" if scope else n.name
                if loose := _loose(n.returns):
                    bad.append(f"{path}:{qual}:return: annotated TurnAccess with {loose}")
                a = n.args
                pos = a.posonlyargs + a.args
                with_default = [x.arg for x, _ in zip(reversed(pos), reversed(a.defaults), strict=False)]
                with_default += [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d is not None]
                bad += [f"{path}:{qual}:{p}: parameter has a default" for p in with_default if p in AUTHORITY_PARAMS]
    return sorted(bad)


def _none_like(node: ast.AST | None, none_names: set[str]) -> bool:
    """A value that means "no tier": a literal (None or any constant), a name bound to None in the function, or an
    expression with such a branch (``x if c else None``, ``a or None``)."""
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id in none_names
    if isinstance(node, ast.IfExp):
        return _none_like(node.body, none_names) or _none_like(node.orelse, none_names)
    if isinstance(node, ast.BoolOp):
        return any(_none_like(v, none_names) for v in node.values)
    return False


def _none_names(tree: ast.AST) -> dict[str, set[str]]:
    """scope -> names assigned the literal None anywhere in that scope."""
    out: dict[str, set[str]] = {}
    for n, scope in walk_scoped(tree):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and n.value.value is None:
            out.setdefault(scope, set()).update(t.id for t in n.targets if isinstance(t, ast.Name))
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and isinstance(n.value, ast.Constant) \
                and n.value.value is None:
            out.setdefault(scope, set()).add(n.target.id)
    return out


# What marks a value as coming from the turn: a parameter annotated with one of these types (the tier, the tool
# context, the turn, the viewer, the identity resolver), or anything computed from such a value.
TURN_TYPES = {"TurnAccess", "ToolContext", "Turn", "Viewer", "IdentityRuntime"}


def _function_nodes(tree: ast.AST) -> dict[str, ast.AST]:
    out = {}
    for n, scope in walk_scoped(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[f"{scope}.{n.name}" if scope else n.name] = n
    return out


def _all_args(fn: ast.AST) -> list[ast.arg]:
    a = fn.args
    return a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else [])


def _callee(e: ast.Call) -> str:
    return e.func.attr if isinstance(e.func, ast.Attribute) else getattr(e.func, "id", "")


def _derived(e: ast.AST | None, sources: set[str]) -> bool:
    """True if ``e`` is computed from a turn value: a name in ``sources``, an attribute or subscript of one, a call with
    a derived argument or receiver (a call whose callee name has "viewer" in it, ``Viewer`` or ``make_viewer``, also
    needs a derived first argument), a conditional or an ``or``/``and`` whose EVERY branch is derived (a literal or
    constant fallback is not: ``x or 'owner'`` is what a widening looks like). Constants, module-level constants and
    values built from other parameters are not."""
    if e is None or isinstance(e, ast.Constant):
        return False
    if isinstance(e, ast.Name):
        return e.id in sources
    if isinstance(e, (ast.Attribute, ast.Subscript)):
        return _derived(e.value, sources)
    if isinstance(e, ast.IfExp):
        return _derived(e.body, sources) and _derived(e.orelse, sources)
    if isinstance(e, ast.BoolOp):
        return all(_derived(v, sources) for v in e.values)
    if isinstance(e, ast.Call):
        if "viewer" in _callee(e).lower():
            first = e.args[0] if e.args else next((k.value for k in e.keywords if k.arg in ("profile", "user")), None)
            return _derived(first, sources)
        parts = [*e.args, *(k.value for k in e.keywords)] + ([e.func.value] if isinstance(e.func, ast.Attribute) else [])
        return any(_derived(x, sources) for x in parts)
    return False


def _turn_sources(tree: ast.AST) -> dict[str, set[str]]:
    """scope -> names that carry the turn there: turn-typed parameters of the scope and its enclosing functions, and
    locals built from them. EVERY binding of a name must be derived: a parameter that is also assigned, defaulted or
    looped over a non-derived value (``access = ALL_ACCESS``, ``def f(x: TurnAccess = OWNER)``, ``for v in (Viewer('o'),)``)
    stops being a source, and a parameter of an inner function shadows the outer name."""
    funcs = _function_nodes(tree)
    binds: dict[str, dict[str, list[ast.AST | None]]] = {}

    def bind(scope: str, name: str, value: ast.AST | None) -> None:
        binds.setdefault(scope, {}).setdefault(name, []).append(value)

    for n, scope in walk_scoped(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                for leaf in ast.walk(t):
                    if isinstance(leaf, ast.Name):
                        bind(scope, leaf.id, n.value if isinstance(t, ast.Name) else None)
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and isinstance(n.target, ast.Name):
            bind(scope, n.target.id, n.value)
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            for leaf in ast.walk(n.target):
                if isinstance(leaf, ast.Name):
                    bind(scope, leaf.id, n.iter if isinstance(n.target, ast.Name) else None)
        elif isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name):
            bind(scope, n.target.id, n.value)
    typed: dict[str, set[str]] = {}
    own_params: dict[str, set[str]] = {}
    for q, f in funcs.items():
        args = _all_args(f)
        own_params[q] = {a.arg for a in args}
        typed[q] = {a.arg for a in args if a.annotation is not None and _names(a.annotation) & TURN_TYPES}
        pos = f.args.posonlyargs + f.args.args
        for a, d in [*zip(reversed(pos), reversed(f.args.defaults), strict=False),
                     *((x, d) for x, d in zip(f.args.kwonlyargs, f.args.kw_defaults, strict=True) if d is not None)]:
            bind(q, a.arg, d)  # a default is a binding too
    scopes = {"", *funcs, *binds}
    out: dict[str, set[str]] = {q: set() for q in scopes}
    for _ in range(8):
        for q in sorted(scopes, key=len):
            parent = q.rsplit(".", 1)[0] if "." in q else ""
            inherited = (out.get(parent, set()) - own_params.get(q, set())) if q else set()
            cur = inherited | typed.get(q, set()) | out[q]
            names = set(binds.get(q, {})) | typed.get(q, set())
            keep = set(typed.get(q, set()))
            for name in names:
                values = binds.get(q, {}).get(name, [])
                if name in typed.get(q, set()) and not values:
                    continue
                if not (values and all(_derived(v, cur) for v in values)):
                    keep.discard(name)
                    cur.discard(name)
                else:
                    keep.add(name)
            out[q] = inherited | keep
    return out


def unauthorized_dispatch_calls(files: dict[str, str]) -> list[str]:
    """In the shim and tool sources, whatever the receiver or nesting (methods, module level, lambdas):
    ``.run(...)`` and ``run_llm(...)`` must pass ``access=`` that is not None-like and is derived from the turn; a
    memory ``search(q, viewer)`` must pass a viewer derived from the turn; an ``Event`` must carry a ``said_by`` derived
    from the turn. A module-level constant, a literal, or a local built from either is not derived. Keyed
    ``path:function:what`` (one entry per call)."""
    bad = []
    for path, src in sorted(source_files(files).items()):
        if not path.startswith(DISPATCH_SCOPE):
            continue
        tree = ast.parse(src)
        none_names = _none_names(tree)
        sources = _turn_sources(tree)
        shadowed: dict[int, set[str]] = {}
        for lam in (x for x in ast.walk(tree) if isinstance(x, ast.Lambda)):  # a lambda's own parameters shadow the turn
            for sub_node in ast.walk(lam.body):
                shadowed.setdefault(id(sub_node), set()).update(a.arg for a in _all_args(lam))
        for n, scope in walk_scoped(tree):
            if not isinstance(n, ast.Call):
                continue
            here = scope or "<module>"
            src_names = sources.get(scope, set()) - shadowed.get(id(n), set())
            f = n.func
            attr = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            recv = (f.value.attr if isinstance(f.value, ast.Attribute) else getattr(f.value, "id", "")) \
                if isinstance(f, ast.Attribute) else ""
            if (attr == "run" and isinstance(f, ast.Attribute) and recv not in NOT_DISPATCH_RECEIVERS) or attr == "run_llm":
                kw = {k.arg: k.value for k in n.keywords}
                if "access" not in kw:
                    bad.append(f"{path}:{here}:{attr} without access=")
                elif _none_like(kw["access"], none_names.get(scope, set())):
                    bad.append(f"{path}:{here}:{attr} with a None or literal access=")
                elif not _derived(kw["access"], src_names):
                    bad.append(f"{path}:{here}:{attr} with an access= not derived from the turn")
            elif attr == "search" and isinstance(f, ast.Attribute) and recv not in NOT_DISPATCH_RECEIVERS \
                    and (len(n.args) >= 2 or any(k.arg == "viewer" for k in n.keywords)):
                v = n.args[1] if len(n.args) > 1 else next(k.value for k in n.keywords if k.arg == "viewer")
                if not _derived(v, src_names):
                    bad.append(f"{path}:{here}:memory search with a viewer not derived from the turn")
            elif attr == "Event" and recv not in NOT_DISPATCH_RECEIVERS:  # not threading.Event or asyncio.Event
                said = next((k.value for k in n.keywords if k.arg == "said_by"), None)
                spread = [k.value for k in n.keywords if k.arg is None]
                if n.args:
                    bad.append(f"{path}:{here}:memory event with positional arguments (pass said_by= by keyword)")
                elif said is None and not spread:
                    bad.append(f"{path}:{here}:memory event without said_by")
                elif (said is not None and not _derived(said, src_names)) or (said is None and not all(
                        _derived(x, src_names) for x in spread)):
                    bad.append(f"{path}:{here}:memory event with a said_by not derived from the turn")
    return sorted(bad)


def _public_names(src: str) -> list[str]:
    out = []
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
            out.append(n.name)
        if isinstance(n, ast.ClassDef) and n.name == "Action":
            out += [f"Action.{s.targets[0].id}" for s in n.body if isinstance(s, ast.Assign)]
    return out


def _dotted(path: str) -> str:
    parts = path.split("/src/", 1)[1][:-3].split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _import_table(path: str, tree: ast.AST) -> dict[str, tuple[str, str | None]]:
    """local name -> (module, name) for ``from m import name [as local]``, (module, None) for ``import m as local``."""
    here = _dotted(path)
    package = here if path.endswith("__init__.py") else here.rsplit(".", 1)[0] if "." in here else ""
    out: dict[str, tuple[str, str | None]] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            if n.level:
                base = package.rsplit(".", n.level - 1)[0] if n.level > 1 else package
                mod = f"{base}.{mod}" if mod else base
            for a in n.names:
                out[a.asname or a.name] = (mod, a.name)
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.asname:
                    out[a.asname] = (a.name, None)
    return out


def unreachable_gates(files: dict[str, str], modules: tuple[str, ...] = GATE_MODULES) -> list[str]:
    """Public functions, classes and ``Action`` members of the gate and identity modules that no production module
    outside the defining one (and outside every package ``__init__``) uses: a name only imported or re-exported, or
    only a same-named local, does not count, and a listed module that is missing is itself a violation. A use is a
    non-import reference to a name imported from the defining module (through re-exports) or through a module alias.
    Keyed ``path:name``."""
    prod = {p: ast.parse(s) for p, s in source_files(files).items()}
    reexports = {}
    for p, t in prod.items():
        if p.endswith("__init__.py"):
            for local, (mod, name) in _import_table(p, t).items():
                if name is not None:
                    reexports[(_dotted(p), local)] = (mod, name)

    def resolve(entry: tuple[str, str | None]) -> tuple[str, str | None]:
        for _ in range(5):
            if entry not in reexports:
                break
            entry = reexports[entry]
        return entry

    bad = []
    for mod in modules:
        if mod not in files:
            bad.append(f"{mod}: gate module is missing")
            continue
        target = _dotted(mod)
        parent, _, stem = target.rpartition(".")
        callers = [(p, t) for p, t in prod.items() if p != mod and not p.endswith("__init__.py")]
        for name in _public_names(files[mod]):
            cls, _, member = name.partition(".")
            found = False
            for p, t in callers:
                table = {k: resolve(v) for k, v in _import_table(p, t).items()}
                direct = {k for k, v in table.items() if v == (target, cls)}
                alias = {k for k, v in table.items() if v == (target, None) or v == (parent, stem)}
                for n in ast.walk(t):
                    if isinstance(n, ast.Attribute):
                        v = n.value
                        if member and isinstance(v, ast.Name) and v.id in direct and n.attr == member:
                            found = True
                        elif member and isinstance(v, ast.Attribute) and n.attr == member and v.attr == cls \
                                and isinstance(v.value, ast.Name) and v.value.id in alias:
                            found = True
                        elif not member and isinstance(v, ast.Name) and v.id in alias and n.attr == cls:
                            found = True
                    elif not member and isinstance(n, ast.Name) and n.id in direct:
                        found = True
                    if found:
                        break
                if found:
                    break
            if not found:
                bad.append(f"{mod}:{name}")
    return sorted(bad)


def fuzzy_match_imports(files: dict[str, str]) -> list[str]:
    """difflib and friends in the speakerid and identity modules: names that carry authority are matched exactly."""
    bad = []
    for path, src in sorted(files.items()):
        if path.startswith(SPEAKERID) or path == SHIM_IDENTITY:
            for n in ast.walk(ast.parse(src)):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else (
                    [n.module or ""] if isinstance(n, ast.ImportFrom) and n.level == 0 else [])
                bad += [f"{path}:{m}" for m in mods if m.split(".")[0] in FUZZY_LIBS]
    return sorted(bad)


def allowlist_problems(found: list[str], allowed: dict[str, tuple[str, int]]) -> list[str]:
    """``allowed`` maps a violation key to (issue, count). A key not allowed, a count that grew, a count that
    shrank (the code was fixed: lower or delete the entry) and an issue that is not a known one are all problems."""
    seen = Counter(found)
    bad = []
    for key, n in seen.items():
        if key not in allowed:
            bad.append(f"new violation: {key}")
        elif n > allowed[key][1]:
            bad.append(f"more than allowed ({n} > {allowed[key][1]}): {key}")
    for key, (issue, n) in allowed.items():
        if seen.get(key, 0) < n:
            bad.append(f"fixed ({seen.get(key, 0)} of {n}): lower or delete the allowlist entry {key}")
        if not re.fullmatch(r"#\d+", issue) or issue not in KNOWN_ISSUES:
            bad.append(f"{key}: {issue!r} is not a known issue (KNOWN_ISSUES)")
    return sorted(bad)


# Known violations: key -> (issue, count). Fixing one means lowering or deleting its entry.
OPTIONAL_AUTHORITY_ALLOWED: dict[str, tuple[str, int]] = {
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:FastPath._base_turn:access: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:FastPath._base_turn:access: parameter has a default": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:FastPath.begin:access: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:FastPath.begin:access: parameter has a default": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:FastPath.log_direct:access: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:FastPath.log_direct:access: parameter has a default": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:Turn:access: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:Turn:access: field has a default": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/identity.py:acts_as_device_owner:access: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/server.py:chat:access: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/server.py:chat:access: field has a default": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/server.py:run_llm:access: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/server.py:run_llm:access: parameter has a default": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/skills.py:ShimTools.run:access: parameter has a default": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/access.py:Resolution:would_be: annotated TurnAccess with None": (AUTHORITY_ISSUE, 1),
}
UNAUTHORIZED_CALL_ALLOWED: dict[str, tuple[str, int]] = {
    "apps/ha-voice-shim/src/ha_voice_shim/fastpath.py:FastPath.begin:run without access=": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/server.py:chat:run_llm with a None or literal access=": (AUTHORITY_ISSUE, 1),
    "apps/ha-voice-shim/src/ha_voice_shim/server.py:run_llm:run with an access= not derived from the turn": (AUTHORITY_ISSUE, 1),
}
UNREACHABLE_GATE_ALLOWED: dict[str, tuple[str, int]] = {
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/access.py:UnknownVoice": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/access.py:enforce_access": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/access.py:restore_via_factor": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.ANSWER": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.CONTROL_DEVICE": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.ENABLE_HOSTED_AUDIO": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.LOCK": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.PURCHASE": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.READ_MEMORY": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.SET_TIMER": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.USE_HOSTED_MODEL": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.USE_HOSTED_SWITCH": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.WEB_SEARCH": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.WIDEN_VISIBILITY": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:Action.WRITE_MEMORY": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:FakeSecondFactor": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/gate.py:GateResult": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/ledger.py:Match": (AUTHORITY_ISSUE, 1),
    "libs/onmysayso-voice/src/onmysayso_voice/speakerid/ledger.py:norm": (AUTHORITY_ISSUE, 1),
}


def test_authority_is_never_optional_or_defaulted():
    assert allowlist_problems(optional_authority_violations(tracked_py()), OPTIONAL_AUTHORITY_ALLOWED) == []


def test_every_dispatch_call_passes_the_turns_access():
    assert allowlist_problems(unauthorized_dispatch_calls(tracked_py()), UNAUTHORIZED_CALL_ALLOWED) == []


def test_gates_are_reachable_from_production_code():
    assert allowlist_problems(unreachable_gates(tracked_py()), UNREACHABLE_GATE_ALLOWED) == []


def test_no_fuzzy_matching_where_names_carry_authority():
    assert fuzzy_match_imports(tracked_py()) == []


def test_known_issues_are_numbered_and_described():
    assert KNOWN_ISSUES and all(re.fullmatch(r"#\d+", k) and v for k, v in KNOWN_ISSUES.items())


def test_seeded_allowlist_problems_are_caught():
    ok = {"a": ("#1", 2)}
    assert allowlist_problems(["a", "a"], ok) == []
    assert allowlist_problems(["a", "a", "a"], ok) == ["more than allowed (3 > 2): a"]  # a new one in an allowed file
    assert allowlist_problems(["a", "b", "a"], ok) == ["new violation: b"]
    assert allowlist_problems(["a"], ok) == ["fixed (1 of 2): lower or delete the allowlist entry a"]  # 4 of 5 removed
    assert allowlist_problems([], ok) == ["fixed (0 of 2): lower or delete the allowlist entry a"]
    assert allowlist_problems(["a"], {"a": ("#999", 1)}) == ["a: '#999' is not a known issue (KNOWN_ISSUES)"]
    assert allowlist_problems(["a"], {"a": ("later", 1)}) == ["a: 'later' is not a known issue (KNOWN_ISSUES)"]


OPT = "libs/a/src/a/x.py"


def test_seeded_optional_authority_is_caught():
    cases = {
        "def f(access: TurnAccess | None = None): ...": [f"{OPT}:f:access: annotated TurnAccess with None",
                                                          f"{OPT}:f:access: parameter has a default"],
        "def f(a: 'TurnAccess | None'): ...": [f"{OPT}:f:a: annotated TurnAccess with None"],
        "def f(a: Optional[TurnAccess]): ...": [f"{OPT}:f:a: annotated TurnAccess with Optional"],
        "def f(a: Any | TurnAccess): ...": [f"{OPT}:f:a: annotated TurnAccess with Any"],
        "def f() -> TurnAccess | None: ...": [f"{OPT}:f:return: annotated TurnAccess with None"],
        "def f(*, tier=1): ...": [f"{OPT}:f:tier: parameter has a default"],
        "async def f(tier, access=None): ...": [f"{OPT}:f:access: parameter has a default"],
        "class C:\n    access: TurnAccess = X\n": [f"{OPT}:C:access: field has a default"],
        "class C:\n    def m(self, access: TurnAccess | None): ...\n": [f"{OPT}:C.m:access: annotated TurnAccess with None"],
        "def f(*, access: TurnAccess): ...": [],
        "def f(access: TurnAccess, other=None): ...": [],
    }
    for src, want in cases.items():
        assert optional_authority_violations({OPT: src}) == sorted(want), src
    assert optional_authority_violations({"libs/a/tests/t.py": "def f(access=None): ..."}) == []  # tests are out of scope


def test_a_second_optional_annotation_in_the_same_file_is_a_new_entry():
    one = optional_authority_violations({OPT: "def a(x: TurnAccess | None): ...\n"})
    three = optional_authority_violations({OPT: "def a(x: TurnAccess | None): ...\ndef b(y: TurnAccess | None): ...\n"
                                                "class C:\n    z: TurnAccess | None\n"})
    assert len(one) == 1 and len(three) == 3 and one != three
    allowed = {k: ("#1", 1) for k in one}
    assert allowlist_problems(one, allowed) == []
    assert len(allowlist_problems(three, allowed)) == 2  # the two new ones; removing annotations is "fixed" instead
    twice = optional_authority_violations({OPT: "def a(x: TurnAccess | None): ...\ndef a(x: TurnAccess | None): ...\n"})
    assert twice == one * 2 and allowlist_problems(twice, allowed)  # the same key twice exceeds a count of one


SHIM = "apps/ha-voice-shim/src/ha_voice_shim/x.py"


def test_seeded_dispatch_violations_are_caught():
    flagged = {
        "run without access": "def f(shim):\n    shim.run('a', {})\n",
        "access=None": "def f(shim):\n    shim.run('a', {}, access=None)\n",
        "run_llm access=None": "def f():\n    run_llm(b, u, m, fast, turn, access=None)\n",
        "run_llm without access": "def f():\n    run_llm(b, u, m, fast, turn)\n",
        "self.tools.run": "class C:\n    def f(self):\n        self.tools.run('a', {})\n",
        "fast.tools.run": "def f(fast):\n    fast.tools.run('a', {})\n",
        "any receiver": "def f(s):\n    s.run('a', {})\n",
        "module level": "shim.run('a', {})\n",
        "lambda": "g = lambda shim: shim.run('a', {})\n",
        "name bound to None": "def f(shim):\n    a = None\n    shim.run('a', {}, access=a)\n",
        "conditional None": "def f(shim, t: Turn):\n    shim.run('a', {}, access=t.access if t else None)\n",
        "or None": "def f(shim, t: Turn):\n    shim.run('a', {}, access=t or None)\n",
        "literal access": "def f(shim):\n    shim.run('a', {}, access='adult')\n",
        "module constant access": "ALL_ACCESS = make()\ndef f(shim):\n    shim.run('a', {}, access=ALL_ACCESS)\n",
        "access rebuilt from the device config": "def f(shim, cfg):\n    a = device_access(cfg)\n    shim.run('a', {}, access=a)\n",
        "access from an untyped parameter": "def f(shim, access):\n    shim.run('a', {}, access=access)\n",
        "mem.search literal viewer": "def f(mem):\n    mem.search('q', 'someone')\n",
        "memory.search owner Viewer": "def f(memory):\n    memory.search('q', Viewer('owner'))\n",
        "viewer kw literal": "def f(memory):\n    memory.search('q', viewer=Viewer(profile='owner'))\n",
        "viewer bound to None": "def f(m):\n    v = None\n    m.search('q', v)\n",
        "local assigned from a literal constructor": "def f(memory):\n    v = Viewer('owner')\n    memory.search('q', v)\n",
        "module-level owner viewer": "OWNER_VIEWER = Viewer('owner')\ndef f(memory):\n    memory.search('q', OWNER_VIEWER)\n",
        "viewer with a literal profile but a turn flag": "def f(memory, c: ToolContext):\n    memory.search('q', Viewer('owner', local=c.private))\n",
        "one assignment derived, one literal": "def f(memory, c: ToolContext, wide):\n    v = Viewer(c.user)\n    if wide:\n"
                                              "        v = Viewer('owner')\n    memory.search('q', v)\n",
        "turn parameter rebound to a constant": "def f(shim, access: TurnAccess):\n    access = ALL_ACCESS\n    shim.run('a', {}, access=access)\n",
        "turn parameter rebound in one branch": "def f(shim, access: TurnAccess, wide):\n    if wide:\n        access = ALL_ACCESS\n"
                                                "    shim.run('a', {}, access=access)\n",
        "turn parameter rebound by a loop over constants": "def f(shim, access: TurnAccess):\n    for access in (A, B):\n"
                                                           "        shim.run('a', {}, access=access)\n",
        "viewer parameter rebound to an owner viewer": "def f(memory, viewer: Viewer):\n    viewer = Viewer('owner')\n    memory.search('q', viewer)\n",
        "turn parameter rebound to the device config": "def f(shim, access: TurnAccess, cfg):\n    access = device_access(cfg)\n"
                                                       "    shim.run('a', {}, access=access)\n",
        "typed parameter with a constant default": "def f(shim, access: TurnAccess = OWNER_ACCESS):\n    shim.run('a', {}, access=access)\n",
        "typed parameter with a None default": "def f(shim, access: TurnAccess | None = None):\n    shim.run('a', {}, access=access)\n",
        "lambda parameter with a default shadows the turn": "def f(shim, access: TurnAccess):\n"
                                                            "    g = lambda access=None: shim.run('a', {}, access=access)\n",
        "inner function parameter shadows the turn": "def f(shim, access: TurnAccess):\n    def g(access):\n"
                                                     "        return shim.run('a', {}, access=access)\n",
        "or a wide fallback": "def f(shim, access: TurnAccess):\n    shim.run('a', {}, access=access or ALL_ACCESS)\n",
        "attribute or a wide fallback": "def f(shim, t: Turn):\n    shim.run('a', {}, access=t.access or ALL_ACCESS)\n",
        "viewer from an or literal": "def f(memory, c: ToolContext):\n    memory.search('q', Viewer(c.user or 'owner'))\n",
        "factory with a literal owner": "def f(memory):\n    memory.search('q', make_viewer('owner'))\n",
        "qualified Viewer with a literal owner": "def f(memory):\n    memory.search('q', model.Viewer('owner'))\n",
        "factory with a literal owner and a turn flag": "def f(memory, c: ToolContext):\n    memory.search('q', make_viewer('owner', local=c.private))\n",
        "event with positional arguments": "def f(c: ToolContext):\n    return Event('s', c.user, 'k', 't')\n",
        "event built from a literal dict": "def f():\n    return Event(**{'said_by': 'owner'})\n",
        "event spread of a non-turn name": "def f(fields):\n    return Event(**fields)\n",
        "event without said_by": "def f(c: ToolContext):\n    return Event(session_id=c.session)\n",
        "event literal said_by": "def f():\n    return Event(said_by='owner', text='x')\n",
        "event said_by a module constant": "OWNER = 'o'\ndef f():\n    return Event(said_by=OWNER, text='x')\n",
        "event said_by conditional literals": "def f(c: ToolContext):\n    return Event(said_by='o' if c.private else 'p')\n",
    }
    for what, src in flagged.items():
        assert len(unauthorized_dispatch_calls({SHIM: src})) == 1, what
    ok = ("def f(shim, c: ToolContext, memory, viewer: Viewer, fast, turn: Turn, access: TurnAccess):\n"
          "    shim.run('t', {}, access=c.access)\n    run_llm(b, access=turn.access if turn else access)\n"
          "    fast.tools.run('t', {}, access=access)\n    memory.search('q', viewer)\n"
          "    memory.search('q', Viewer(c.user, local=c.private))\n    Event(said_by=c.user)\n    Event(**c.fields)\n    threading.Event()\n"
          "    v = Viewer(access.person, local=False)\n    memory.search('q', v)\n"
          "    w = viewer_for(access)\n    memory.search('q', w)\n"
          "    rx.search(text)\n    re.search(p, text)\n    asyncio.run(main())\n    other.append(1)\n"
          "    def inner():\n        return shim.run('t', {}, access=access)\n")
    assert unauthorized_dispatch_calls({SHIM: ok}) == []
    assert unauthorized_dispatch_calls({"apps/ptt-demo/src/ptt_demo/p.py": "def f(a):\n    a.run('x')\n"}) == []  # out of scope
    assert unauthorized_dispatch_calls({"libs/onmysayso-tools/tests/t.py": "shim.run('a', {})\n"}) == []


def test_dispatch_violations_are_keyed_by_function():
    src = "def one(shim):\n    shim.run('a', {})\n\ndef two(shim):\n    shim.run('a', {})\n    shim.run('b', {})\n"
    assert unauthorized_dispatch_calls({SHIM: src}) == [f"{SHIM}:one:run without access=", f"{SHIM}:two:run without access=",
                                                        f"{SHIM}:two:run without access="]


GATE = SPEAKERID + "gate.py"
GATE_SRC = "import enum\nclass Action(enum.Enum):\n    LOCK = 1\n    SET = 2\ndef authorize(a): ...\ndef refuse(a): ...\ndef _p(): ...\n"


def test_seeded_unreachable_gate_is_caught():
    caller = "from onmysayso_voice.speakerid.gate import authorize, Action\nx = Action.SET\nauthorize(1)\n"
    files = {GATE: GATE_SRC, "apps/a/src/a/s.py": caller, "apps/a/tests/test_s.py": "refuse(1)\nAction.LOCK\n"}
    assert unreachable_gates(files, (GATE,)) == sorted([f"{GATE}:Action.LOCK", f"{GATE}:refuse"])  # a test's use is not a caller
    files["apps/a/src/a/more.py"] = ("from onmysayso_voice.speakerid import gate\nfrom onmysayso_voice.speakerid.gate import Action as A\n"
                                     "gate.refuse(2)\nA.LOCK\n")
    assert unreachable_gates(files, (GATE,)) == []  # a module alias and an import alias are real uses
    assert unreachable_gates({GATE: GATE_SRC}, (GATE,)) != []  # the defining module's own use never counts


def test_a_reexport_or_a_same_named_local_is_not_a_caller():
    base = {GATE: "def authorize(): ...\n"}
    assert unreachable_gates({**base, SPEAKERID + "__init__.py": "from .gate import authorize\n"}, (GATE,)) == [f"{GATE}:authorize"]
    assert unreachable_gates({**base, SPEAKERID + "__init__.py": "from onmysayso_voice.speakerid.gate import authorize\n"
                              "x = authorize\n"}, (GATE,)) == [f"{GATE}:authorize"]  # __init__ never counts
    local = {**base, "libs/a/src/a/y.py": "def f():\n    authorize = 1\n    return authorize\n"}
    assert unreachable_gates(local, (GATE,)) == [f"{GATE}:authorize"]
    imported_only = {**base, "libs/a/src/a/y.py": "from onmysayso_voice.speakerid.gate import authorize\n"}
    assert unreachable_gates(imported_only, (GATE,)) == [f"{GATE}:authorize"]  # an import alone is not a use
    other = {**base, "libs/a/src/a/y.py": "from elsewhere import authorize\nauthorize()\n"}
    assert unreachable_gates(other, (GATE,)) == [f"{GATE}:authorize"]  # same name from another module
    via_package = {**base, SPEAKERID + "__init__.py": "from .gate import authorize\n",
                   "libs/a/src/a/y.py": "from onmysayso_voice.speakerid import authorize\nauthorize()\n"}
    assert unreachable_gates(via_package, (GATE,)) == []  # a caller through the package re-export is a caller
    relative = {**base, SPEAKERID + "ledger.py": "from .gate import authorize\nauthorize()\n"}
    assert unreachable_gates(relative, (GATE,)) == []


def test_a_missing_gate_module_is_a_violation():
    assert unreachable_gates({}, GATE_MODULES) == sorted(f"{m}: gate module is missing" for m in GATE_MODULES)
    assert all(m in tracked_py() for m in GATE_MODULES), "a listed gate module must exist in the tree"
    assert not [v for v in unreachable_gates(tracked_py()) if "missing" in v]


def test_seeded_fuzzy_matching_is_caught():
    for body in ("import difflib\n", "from rapidfuzz import fuzz\n", "import Levenshtein as L\n"):
        for path in (SPEAKERID + "policy.py", SHIM_IDENTITY):
            assert len(fuzzy_match_imports({path: body})) == 1, (path, body)
    assert fuzzy_match_imports({"apps/a/src/a/x.py": "import difflib\n", SHIM_IDENTITY: "import re\n"}) == []


def test_conversation_post_needs_the_exact_guard_before_it():
    base = sources()["ha.py"]
    assert ha_write_violations({**sources(), "ha.py": base}) == []
    body = "{'text': text, 'language': 'en', 'agent_id': 'conversation.home_assistant'}"
    call = f"self._req('POST', '/api/conversation/process', {body})"
    guard = "check_conversation('/api/conversation/process', 'conversation.home_assistant')"

    def extra(code):
        return {**sources(), "ha.py": base + "\n\ndef sneaky(self, text, agent_id):\n" + code}
    assert ha_write_violations(extra(f"    {guard}\n    return {call}\n")) == []
    assert ha_write_violations(extra(f"    return {call}\n"))  # no guard
    assert ha_write_violations(extra(f"    return {call}\n    {guard}\n"))  # guard after the write
    assert ha_write_violations(extra(f"    check_conversation('/api/conversation/process', agent_id)\n    return {call}\n"))
    assert ha_write_violations(extra(f"    {guard}\n    return self._req('POST', '/api/conversation/other', {body})\n"))
    assert ha_write_violations(extra(f"    if agent_id:\n        {guard}\n    return {call}\n"))  # the guard may not run
    # the body must pin the agent literal and have exactly the expected shape
    var_agent = "{'text': text, 'language': 'en', 'agent_id': agent_id}"
    assert ha_write_violations(extra(f"    {guard}\n    return self._req('POST', '/api/conversation/process', {var_agent})\n"))
    extra_key = "{'text': text, 'language': 'en', 'agent_id': 'conversation.home_assistant', 'x': 1}"
    assert ha_write_violations(extra(f"    {guard}\n    return self._req('POST', '/api/conversation/process', {extra_key})\n"))
    assert ha_write_violations(extra(f"    {guard}\n    return self._req('POST', '/api/conversation/process', {{}})\n"))
    assert ha_write_violations(extra(f"    {guard}\n    return self._req('POST', '/api/conversation/process', body)\n"))


def _review_queue_violations(source: str) -> bool:
    allowed = {"__future__", "json", "os", "stat", "tempfile", "uuid", "collections", "pathlib"}
    os_calls = {"os.getuid", "os.fdopen", "os.replace", "os.path.exists", "os.unlink"}
    tree = ast.parse(source)
    permitted_os_names = {id(n) for call in ast.walk(tree) if isinstance(call, ast.Call)
                          and ast.unparse(call.func) in os_calls for n in ast.walk(call.func)
                          if isinstance(n, ast.Name) and n.id == "os"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in allowed or a.asname for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in {"__future__", "collections.abc", "pathlib"}
                                                or (node.module == "pathlib" and any(a.name != "Path" for a in node.names))
                                                or any(a.asname for a in node.names)):
            return True
        if isinstance(node, ast.Name):
            if node.id == "os" and id(node) not in permitted_os_names:
                return True
            if node.id in {"__import__", "__builtins__", "eval", "exec", "getattr", "globals", "locals", "vars"}:
                return True
        if isinstance(node, ast.Attribute) and (node.attr in {"os", "_os"} or node.attr.startswith("__")):
            return True
        if isinstance(node, ast.Call):
            call = ast.unparse(node.func)
            if call.startswith("os.") and call not in os_calls:
                return True
    return False


def test_game_review_queue_has_no_network_or_process_execution():
    source = ROOT / "core-py" / "household" / "reviews.py"
    assert not _review_queue_violations(source.read_text())
    for seed in ("import asyncio", "from os import system", "import subprocess", "os.system('x')",
                 "os.spawnve(1)", "import multiprocessing", "import os as x", "import pathlib; pathlib.os.system('x')",
                 "import os; x = os; x.system('x')", "from pathlib import os as x", "getattr(os, 'system')('x')"):
        assert _review_queue_violations(seed)


def _hosted_judge_unguarded(source: str) -> bool:
    tree = ast.parse(source)
    def is_judge(node: ast.AST) -> bool:
        return isinstance(node, ast.Call) and ast.unparse(node.func) == "decision_judge.judge"
    def has_gate(test: ast.AST) -> bool:
        if ast.unparse(test) == "decision.hosted_allowed":
            return True
        return isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and any(has_gate(v) for v in test.values)
    guarded = {id(n) for gate in ast.walk(tree) if isinstance(gate, ast.If) and has_gate(gate.test)
               for statement in gate.body for n in ast.walk(statement) if is_judge(n)}
    calls = [n for n in ast.walk(tree) if is_judge(n)]
    return not calls or any(id(n) not in guarded for n in calls)


def test_decision_question_judge_is_behind_turn_hosted_gate():
    source = (ROOT / "core-py" / "household" / "brain.py").read_text()
    assert not _hosted_judge_unguarded(source)
    assert not _hosted_judge_unguarded("if decision.hosted_allowed:\n decision_judge.judge()")
    for seed in ("decision_judge.judge()", "if decision.hosted_allowed:\n pass\nelse:\n decision_judge.judge()",
                 "if decision.hosted_allowed or other:\n decision_judge.judge()",
                 "if decision.decision_model_may_hear or other:\n decision_judge.judge()"):
        assert _hosted_judge_unguarded(seed)


def _is_hosted_gate_test(test: ast.expr) -> bool:
    s = ast.unparse(test)
    if s == "not decision.decision_model_may_hear":
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and len(test.values) == 2:
        terms = {ast.unparse(v) for v in test.values}
        return "not decision.decision_model_may_hear" in terms and bool(
            terms & {"self.local_client is None", "router.local_client is None"}
        )
    return False


def _is_call_hosted_guard(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If) or not (
        len(stmt.body) == 1
        and isinstance(stmt.body[0], ast.Return)
        and stmt.body[0].value is not None
        and ast.unparse(stmt.body[0].value) == "(None, False)"
    ):
        return False
    terms = stmt.test.values if isinstance(stmt.test, ast.BoolOp) and isinstance(stmt.test.op, ast.Or) else [stmt.test]
    return any(
        isinstance(t, ast.BoolOp)
        and isinstance(t.op, ast.And)
        and len(t.values) == 2
        and {ast.unparse(v) for v in t.values} == {"is_hosted", "not decision.decision_model_may_hear"}
        for t in terms
    )


def _is_backend_hosted_guard(fn: ast.FunctionDef) -> bool:
    guard_stmts = [
        stmt
        for stmt in fn.body
        if isinstance(stmt, ast.If)
        and isinstance(stmt.test, ast.BoolOp)
        and isinstance(stmt.test.op, ast.And)
        and any(ast.unparse(v) == "decision.decision_model_may_hear" for v in stmt.test.values)
        and any(ast.unparse(v) == "self.client is not None" for v in stmt.test.values)
        and any(isinstance(s, ast.Return) and "self.client" in ast.unparse(s) for s in stmt.body)
    ]
    if not guard_stmts:
        return False
    guarded_returns = {
        id(n) for stmt in guard_stmts for n in ast.walk(stmt) if isinstance(n, ast.Return) and "self.client" in ast.unparse(n)
    }
    return all(
        id(n) in guarded_returns
        for n in ast.walk(fn)
        if isinstance(n, ast.Return) and "self.client" in ast.unparse(n)
    )


def _is_backend_pick_guard(fn: ast.FunctionDef) -> bool:
    """A later pick returns the local client before the hosted one can be reached."""
    for stmt in fn.body:
        if isinstance(stmt, ast.If):
            if ast.unparse(stmt.test) == "stage == 'pick' and (not decision.decision_model_may_pick)":
                return all(isinstance(s, ast.Return) and "self.client" not in ast.unparse(s) for s in stmt.body)
            if "self.client" in ast.unparse(stmt):
                return False
    return False


def _early_return_hosted_gate(fn: ast.FunctionDef, *target_calls: str) -> bool:
    """True if ``fn`` returns ``None`` when ``not decision.decision_model_may_hear`` (with no local backend) before ``target_calls``."""
    gate_line: int | None = None
    for stmt in fn.body:
        if isinstance(stmt, ast.If) and stmt.body and all(
            isinstance(s, ast.Return) and (s.value is None or (isinstance(s.value, ast.Constant) and s.value.value is None))
            for s in stmt.body
        ):
            test = stmt.test
            terms = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) else [test]
            if any(_is_hosted_gate_test(t) for t in terms):
                gate_line = stmt.lineno
                break
    calls = [
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and ast.unparse(n.func) in target_calls
    ]
    return gate_line is not None and bool(calls) and all(line > gate_line for line in calls)


def _skill_router_choose_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    problems: list[str] = []
    # Only _call_with_timeout (or a function nested inside it) may call .choose on a backend client.
    allowed_choose: set[int] = set()
    call_fn = funcs.get("_call_with_timeout")
    if call_fn is not None:
        choose_nodes = [
            node
            for node in ast.walk(call_fn)
            if isinstance(node, ast.Call) and ast.unparse(node.func) in ("self.client.choose", "backend.choose")
        ]
        allowed_choose = {id(node) for node in choose_nodes}
        guard_lines = [stmt.lineno for stmt in call_fn.body if _is_call_hosted_guard(stmt)]
        if not guard_lines or (choose_nodes and not all(n.lineno > guard_lines[0] for n in choose_nodes)):
            problems.append("_call_with_timeout lacks decision.decision_model_may_hear guard before calling backend.choose")
    backend_fn = funcs.get("_backend_for")
    if backend_fn is None or not _is_backend_hosted_guard(backend_fn):
        problems.append("SkillRouter._backend_for lacks decision.decision_model_may_hear gate for self.client")
    if backend_fn is None or not _is_backend_pick_guard(backend_fn):
        problems.append("SkillRouter._backend_for lacks the stricter gate for a skill's later picks")
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "choose"
            and ast.unparse(node.func) in ("self.client.choose", "backend.choose")
            and id(node) not in allowed_choose
        ):
            problems.append(f"{ast.unparse(node.func)} called outside _call_with_timeout (line {node.lineno})")
    choose_fn = funcs.get("choose")
    if choose_fn is None or not _early_return_hosted_gate(
        choose_fn, "self._call_with_timeout", "self.choose_option"
    ):
        problems.append("SkillRouter.choose lacks hosted_allowed early-return gate before calling the decision model")
    choose_opt_fn = funcs.get("choose_option")
    if choose_opt_fn is None or not _early_return_hosted_gate(choose_opt_fn, "self._call_with_timeout"):
        problems.append("SkillRouter.choose_option lacks hosted_allowed early-return gate before self._call_with_timeout")
    run_fn = funcs.get("run_routed_skill")
    if run_fn is None or not _early_return_hosted_gate(run_fn, "router.choose"):
        problems.append("run_routed_skill lacks hosted_allowed early-return gate before router.choose")
    if run_fn is None or not _early_return_hosted_gate(run_fn, "router.choose_option"):
        problems.append("run_routed_skill lacks hosted_allowed early-return gate before router.choose_option")
    # Every call to _call_with_timeout in skill_router.py must occur inside choose or choose_option (never ungated).
    allowed_timeout_calls: set[int] = set()
    for allowed_fn in (choose_fn, choose_opt_fn):
        if allowed_fn is not None:
            allowed_timeout_calls.update(
                id(n)
                for n in ast.walk(allowed_fn)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_call_with_timeout"
            )
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_call_with_timeout"
            and id(node) not in allowed_timeout_calls
        ):
            problems.append(f"_call_with_timeout called outside SkillRouter.choose/choose_option (line {node.lineno})")
    # Any other function calling .choose or .choose_option in skill_router.py (outside _call_with_timeout) must be gated.
    for fn_name, fn_node in funcs.items():
        if fn_name in ("choose", "choose_option", "run_routed_skill", "_call_with_timeout"):
            continue
        direct_calls = {
            ast.unparse(n.func)
            for n in ast.walk(fn_node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("choose", "choose_option")
            and id(n) not in allowed_choose
        }
        if direct_calls and not _early_return_hosted_gate(fn_node, *sorted(direct_calls)):
            problems.append(f"{fn_name} calls {sorted(direct_calls)} without hosted_allowed early-return gate")
    return problems


_HOSTED_ROUTER_CALL_ATTRS = frozenset({"choose", "choose_option", "_call_with_timeout"})


def _find_hosted_router_callers(files) -> set[str]:
    out: set[str] = set()
    for p in files:
        if any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _HOSTED_ROUTER_CALL_ATTRS
            for n in ast.walk(ast.parse(p.read_text()))
        ):
            try:
                out.add(p.relative_to(ROOT).as_posix())
            except ValueError:
                out.add(p.name)
    return out


def test_skill_router_choose_is_behind_turn_hosted_gate(tmp_path: Path):
    callers = _find_hosted_router_callers((ROOT / "core-py" / "household").glob("*.py"))
    assert callers == {"core-py/household/questions_judge.py", "core-py/household/skill_router.py"}
    # Seeded direct callers of choose_option / _call_with_timeout must be caught by _find_hosted_router_callers itself.
    for attr in ("choose_option", "_call_with_timeout"):
        seeded = tmp_path / f"caller_{attr}.py"
        seeded.write_text(f"def f(router):\n    return router.{attr}()\n", encoding="utf-8")
        assert _find_hosted_router_callers([seeded]) == {seeded.name}
    benign = tmp_path / "caller_benign.py"
    benign.write_text("def f(router):\n    return router.other()\n", encoding="utf-8")
    assert _find_hosted_router_callers([benign]) == set()
    source = (ROOT / "core-py" / "household" / "skill_router.py").read_text()
    assert _skill_router_choose_violations(source) == []

    # Seed 1: ungated self._call_with_timeout inserted above the gate in SkillRouter.choose while self.choose_option stays gated.
    choose_anchor = "if not permitted or is_compound(text) or (not decision.decision_model_may_hear and self.local_client is None):"
    assert choose_anchor in source
    seed_choose_ungated = source.replace(
        choose_anchor,
        'self._call_with_timeout("{}", INSTRUCTIONS, {}, decision=decision, cancel=cancel, remaining_s=remaining_s)\n        ' + choose_anchor,
        1,
    )
    assert any(
        "SkillRouter.choose lacks hosted_allowed early-return gate" in msg
        for msg in _skill_router_choose_violations(seed_choose_ungated)
    )

    # Seed 2: remove the gate in SkillRouter.choose_option ONLY (SkillRouter.choose remains gated).
    opt_anchor = "if not options or (not decision.decision_model_may_hear and self.local_client is None):"
    assert opt_anchor in source
    seed_opt_ungated = source.replace(opt_anchor, "if not options:", 1)
    assert _skill_router_choose_violations(seed_opt_ungated) == [
        "SkillRouter.choose_option lacks hosted_allowed early-return gate before self._call_with_timeout"
    ]

    # Seed 3: run_routed_skill calls router.choose_option before the gate while router.choose stays gated.
    run_anchor = "    if not decision.decision_model_may_hear and router.local_client is None:\n        return None"
    assert run_anchor in source
    seed_run_opt_ungated = source.replace(
        run_anchor,
        "    router.choose_option(command, {}, instructions='x', decision=decision)\n" + run_anchor,
        1,
    )
    assert _skill_router_choose_violations(seed_run_opt_ungated) == [
        "run_routed_skill lacks hosted_allowed early-return gate before router.choose_option"
    ]

    # Seed 4: remove run_routed_skill's top gate completely.
    seed_run_ungated = source.replace(
        "if not decision.decision_model_may_hear and router.local_client is None:\n        return None", "if False:\n        return None", 1
    )
    assert any(
        "run_routed_skill lacks hosted_allowed early-return gate before router.choose" in msg
        for msg in _skill_router_choose_violations(seed_run_ungated)
    )

    # Seed 5: call self.client.choose outside _call_with_timeout.
    seed_direct_client = source.replace(
        choose_anchor,
        'self.client.choose(ROUTER_MODEL, "{}", INSTRUCTIONS, {})\n        ' + choose_anchor,
        1,
    )
    assert any(
        "self.client.choose called outside _call_with_timeout" in msg
        for msg in _skill_router_choose_violations(seed_direct_client)
    )

    # Seed 6: ungated router._call_with_timeout inside run_routed_skill.
    seed_run_timeout = source.replace(
        run_anchor,
        '    router._call_with_timeout("{}", INSTRUCTIONS, {}, decision=decision)\n' + run_anchor,
        1,
    )
    assert any(
        "_call_with_timeout called outside SkillRouter.choose/choose_option" in msg
        for msg in _skill_router_choose_violations(seed_run_timeout)
    )

    # Seed 7: new helper function in skill_router.py calling self._call_with_timeout without a gate.
    seed_extra_helper = source + '\ndef _extra_bypass(self):\n    return self._call_with_timeout("{}", "", {}, decision=None)\n'
    assert any(
        "_call_with_timeout called outside SkillRouter.choose/choose_option" in msg
        for msg in _skill_router_choose_violations(seed_extra_helper)
    )

    # Seed 8: remove hosted_allowed guard in _backend_for.
    seed_backend = source.replace("if decision.decision_model_may_hear and self.client is not None and not self.disabled:",
                                  "if self.client is not None and not self.disabled:", 1)
    assert any("_backend_for" in msg for msg in _skill_router_choose_violations(seed_backend))

    seed_pick = source.replace('if stage == "pick" and not decision.decision_model_may_pick:',
                               'if stage == "pick" and not decision.decision_model_may_pick and False:', 1)
    assert seed_pick != source
    assert any("later picks" in msg for msg in _skill_router_choose_violations(seed_pick))

    # Seed 9: "or True" and "and False" mutants on every hosted gate.
    seed_backend_or_true = source.replace(
        "if decision.decision_model_may_hear and self.client is not None and not self.disabled:",
        "if (decision.decision_model_may_hear or True) and self.client is not None and not self.disabled:",
        1,
    )
    assert any("_backend_for" in msg for msg in _skill_router_choose_violations(seed_backend_or_true))

    seed_call_and_false = source.replace(
        "if backend is None or (is_hosted and not decision.decision_model_may_hear):",
        "if backend is None or (is_hosted and not decision.decision_model_may_hear and False):",
        1,
    )
    assert any("_call_with_timeout" in msg for msg in _skill_router_choose_violations(seed_call_and_false))

    seed_call_or_true = source.replace(
        "if backend is None or (is_hosted and not decision.decision_model_may_hear):",
        "if backend is None or (is_hosted and not (decision.decision_model_may_hear or True)):",
        1,
    )
    assert any("_call_with_timeout" in msg for msg in _skill_router_choose_violations(seed_call_or_true))

    seed_run_and_false = source.replace(
        "if not decision.decision_model_may_hear and router.local_client is None:\n        return None",
        "if not decision.decision_model_may_hear and False:\n        return None",
        1,
    )
    assert any("run_routed_skill" in msg for msg in _skill_router_choose_violations(seed_run_and_false))

    seed_choose_and_false = source.replace(
        choose_anchor,
        "if not permitted or is_compound(text) or (not decision.decision_model_may_hear and self.local_client is None and False):",
        1,
    )
    assert any("SkillRouter.choose" in msg for msg in _skill_router_choose_violations(seed_choose_and_false))

    seed_choose_or_true = source.replace(
        choose_anchor,
        "if not permitted or is_compound(text) or (not decision.decision_model_may_hear and (self.local_client is None or True)):",
        1,
    )
    assert any("SkillRouter.choose" in msg for msg in _skill_router_choose_violations(seed_choose_or_true))

    seed_opt_and_false = source.replace(
        opt_anchor,
        "if not options or (not decision.decision_model_may_hear and self.local_client is None and False):",
        1,
    )
    assert any("SkillRouter.choose_option" in msg for msg in _skill_router_choose_violations(seed_opt_and_false))

    seed_opt_or_true = source.replace(
        opt_anchor,
        "if not options or (not decision.decision_model_may_hear and (self.local_client is None or True)):",
        1,
    )
    assert any("SkillRouter.choose_option" in msg for msg in _skill_router_choose_violations(seed_opt_or_true))


def test_only_the_brain_decides_which_turns_the_request_log_may_hold():
    """The log keeps speech. ``HouseholdBrain`` holds the one place that applies the memory rules to it; the denial tests through the
    real core are in ``core-py/tests/test_request_log.py``."""
    makers = {p.relative_to(ROOT).as_posix() for p in (ROOT / "core-py" / "household").glob("*.py")
              if re.search(r"\b(?:TurnTrace|RequestLog)\(", p.read_text())}
    assert makers == {"core-py/household/brain.py"}
    allowed = {"__future__", "collections", "dataclasses", "datetime", "json", "logging", "os", "pathlib", "re", "stat", "subprocess",
               "threading", "time", "typing"}

    def imported(source: str) -> set[str]:
        nodes = list(ast.walk(ast.parse(source)))
        return ({a.name.split(".")[0] for n in nodes if isinstance(n, ast.Import) for a in n.names}
                | {(n.module or ".").split(".")[0] for n in nodes if isinstance(n, ast.ImportFrom)})

    assert imported((ROOT / "core-py" / "household" / "request_log.py").read_text()) <= allowed  # nothing that can send it anywhere
    for seed in ("import os, socket", "from http import client", "def f():\n    import urllib.request", "import aiohttp", "from . import llm"):
        assert not imported(seed) <= allowed


def test_question_review_worker_is_separate_from_the_voice_runtime():
    """Operator review is never imported by the live runtime."""
    import ast

    def imports_worker(source: str) -> bool:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                if node.module in ("scripts.review_questions", "review_questions"):
                    return True
                if node.module == "scripts" and any(a.name == "review_questions" for a in node.names):
                    return True
            if isinstance(node, ast.Import) and any(
                a.name in ("scripts.review_questions", "review_questions") for a in node.names
            ):
                return True
        return False

    assert imports_worker("from scripts import review_questions")
    assert imports_worker("import review_questions")
    roots = (CORE_PY, LIVEKIT_AGENT, *sorted((ROOT / "libs").glob("*/src/*")))
    for root in roots:
        for path in root.rglob("*.py"):
            assert not imports_worker(path.read_text()), str(path)


_REQUIRE_DISPATCHER_CALLS = frozenset({"decide_turn", "ask_first_prompt", "TurnDecision"})


def _guarded_decide_ids(tree: ast.AST) -> set[int]:
    """Return ids of ``decide`` calls inside ``<x>.dispatcher.decide(...) if <x>.dispatcher is not None else decide(...)``."""
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.IfExp) and ast.unparse(node.test).endswith("dispatcher is not None"):
            body_fn = node.body.func if isinstance(node.body, ast.Call) else node.body
            if ast.unparse(body_fn).endswith("dispatcher.decide"):
                orelse_fn = node.orelse.func if isinstance(node.orelse, ast.Call) else node.orelse
                if isinstance(orelse_fn, ast.Name) and orelse_fn.id == "decide":
                    guarded.add(id(orelse_fn))
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "access_for_turn":
            for call in ast.walk(fn):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "decide":
                    guarded.add(id(call.func))
    return guarded


def _policy_dispatcher_violations(files: dict[str, str]) -> list[str]:
    bad: list[str] = []
    for path, src in sorted(files.items()):
        if not path.startswith("core-py/household/") or path == "core-py/household/policy_engine.py":
            continue
        tree = ast.parse(src)
        guarded = _guarded_decide_ids(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn_name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if fn_name in _REQUIRE_DISPATCHER_CALLS:
                kw = next((k for k in node.keywords if k.arg == "dispatcher"), None)
                if kw is None or (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                    bad.append(f"{path}:{node.lineno}: {fn_name} omits dispatcher")
            elif fn_name == "access_for_turn":
                bad.append(f"{path}:{node.lineno}: production code calls access_for_turn")
            elif isinstance(node.func, ast.Name) and node.func.id == "decide" and id(node.func) not in guarded:
                bad.append(f"{path}:{node.lineno}: unguarded decide() bypasses PolicyDispatcher")
    return bad


def test_production_policy_calls_require_dispatcher():
    core_files = {p.relative_to(ROOT).as_posix(): p.read_text() for p in CORE_PY.rglob("*.py")}
    assert _policy_dispatcher_violations(core_files) == []
    seeds = [
        "d = decide_turn(ceiling='adult', user='A', mode='normal', guest_hint=False)",
        "d = decide_turn(ceiling='adult', user='A', mode='normal', guest_hint=False, dispatcher=None)",
        "p = ask_first_prompt(None, 'why?', starting=False, in_play=False)",
        "t = TurnDecision(access=a, mode='normal', person='A')",
        "r = decide('memory_start', facts)",
        "a = access_for_turn(ceiling='adult', user='A', guest_hint=False)",
    ]
    for seed in seeds:
        assert _policy_dispatcher_violations({"core-py/household/brain.py": seed}), seed


def test_voice_id_benchmark_and_cohort_store_boundaries():
    """evals/voice_id and score_norm make no outbound network calls; score_norm stays outside git and lazy."""
    voice_id_dir = ROOT / "evals" / "voice_id"
    score_norm = ROOT / "libs" / "onmysayso-voice" / "src" / "onmysayso_voice" / "speakerid" / "score_norm.py"
    for path in (*sorted(voice_id_dir.glob("*.py")), score_norm):
        if path.name.startswith("test_"):
            continue
        assert net_imports(path.read_text()) == set(), f"unexpected network import in {path}"

    # bench.py must not import score_norm at module top level (only lazily inside load_asnorm).
    bench_tree = ast.parse((voice_id_dir / "bench.py").read_text())
    for stmt in bench_tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            assert "score_norm" not in ast.unparse(stmt), "bench.py imports score_norm eagerly"

    # save_cohort must guard its destination with assert_outside_git.
    sn_tree = ast.parse(score_norm.read_text())
    save_fn = next(n for n in sn_tree.body if isinstance(n, ast.FunctionDef) and n.name == "save_cohort")
    calls = {
        (c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", ""))
        for c in ast.walk(save_fn)
        if isinstance(c, ast.Call)
    }
    assert "assert_outside_git" in calls


def test_text_patterns_do_not_backtrack_on_long_input():
    """Each took seconds before the fix; linear matching takes milliseconds, so the bound is wide."""
    from ha_voice_shim.skills import Skills
    from onmysayso_router.route import extract_params
    from onmysayso_tools.logic import TimerManager

    skills = Skills(None, TimerManager(lambda _: None))  # type: ignore[arg-type]  # a timer never calls HA
    start = time.perf_counter()
    assert SHELL_GIT_DIFF.search("git" + " --x" * 40 + " !") is None
    assert SHELL_GIT_DIFF.search("git -C /tmp --no-pager diff --no-ext-diff")
    assert skills.run("timer", {"action": "cancel"}, "cancel " + " " * 4000).ok
    extract_params("send_message", "text sam that" + " " * 40000 + "x\ny")
    assert time.perf_counter() - start < 2.0
