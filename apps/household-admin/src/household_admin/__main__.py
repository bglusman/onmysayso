"""Start the admin page, or the MCP server beside it.

    household-admin --demo                          # a made-up household, to look around
    household-admin --folder ~/my-household         # household.json, satellites/, policies/, secrets.env
    household-admin mcp --folder ~/my-household     # tools over stdio; reading only without a token in ONMYSAYSO_ADMIN_TOKEN
    household-admin openapi                         # the description of the API
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from types import FrameType
from urllib.parse import urlsplit

import uvicorn

from household_admin import demo
from household_admin.auth import Auth
from household_admin.engine import Caller, Engine
from household_admin.live import RealLive
from household_admin.mcp import McpServer, serve_stdio
from household_admin.openapi import openapi
from household_admin.operations import registry
from household_admin.pairing import Pairings
from household_admin.server import AdminApp
from household_admin.store import Refused, Workspace

TOKEN_ENV = "ONMYSAYSO_ADMIN_TOKEN"


def is_this_machine(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _origin(value: str) -> str:
    u = urlsplit(value)
    if u.scheme not in ("http", "https") or not u.hostname or u.path not in ("", "/") or u.query or u.fragment or u.username:
        raise argparse.ArgumentTypeError("an origin is http(s)://<name>, with :<port> unless it is the usual one")
    if u.scheme == "http" and not is_this_machine(u.hostname):
        raise argparse.ArgumentTypeError("another name needs https: the password would cross the network in the clear")
    return f"{u.scheme}://{u.netloc.lower()}"


def _core(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    if not host or not port.isdigit():
        raise argparse.ArgumentTypeError("give it as host:port, such as 127.0.0.1:8765")
    return host, int(port)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="household-admin", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("serve", "mcp", "openapi"), default="serve")
    ap.add_argument("--demo", action="store_true", help="a made-up household that is thrown away at the end")
    ap.add_argument("--folder", type=Path, help="the folder with household.json")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on; anything but this machine needs --tls-cert and --tls-key")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--tls-cert", type=Path)
    ap.add_argument("--tls-key", type=Path)
    ap.add_argument("--allow-origin", action="append", default=[], type=_origin, metavar="URL", help="another address the page is reached by, e.g. https://home.example.ts.net (repeatable)")
    ap.add_argument("--proxy", action="append", default=[], metavar="ADDRESS", help="address of a proxy in front whose word about the visitor's address is believed (repeatable). Without it every "
                    "visitor of a proxy counts as one, which is safe: anybody on that computer could claim to be somebody else")
    ap.add_argument("--core", type=_core, default=("127.0.0.1", 8765), help="where the core listens, to see whether it runs")
    ap.add_argument("--core-url", default="", help="the address a new satellite is told, e.g. wss://core.example.org:8765/ws")
    ap.add_argument("--reset-password", action="store_true", help="forget the password and all apps, and start with a one-time code again")
    ap.add_argument("--log-level", default="warning", choices=("debug", "info", "warning", "error"))
    return ap


class _Server(uvicorn.Server):
    """Open pages hold a connection for news. They are let go first, or stopping would wait for them."""

    def __init__(self, config: uvicorn.Config, app: AdminApp) -> None:
        super().__init__(config)
        self._app = app

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self._app.close()
        super().handle_exit(sig, frame)


def build(folder: Path, *, is_demo: bool, core: tuple[str, int], core_url: str = "", page_address: str = "http://127.0.0.1:8790") -> Engine:
    ws = Workspace(folder, environ={} if is_demo else None)

    def digests() -> list[str]:
        return [str(d.get("token_sha256", "")) for d in ws._household_or_empty().get("devices", []) if isinstance(d, dict)]

    auth = Auth(ws.admin, device_digests=digests)
    live = demo.DemoLive(ws) if is_demo else RealLive(ws, core=core)
    return Engine(ws, live, auth, Pairings(time.time), registry, page_address=page_address, core_url=core_url or (demo.CORE if is_demo else f"ws://{core[0]}:{core[1]}/ws"))


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.what == "openapi":
        print(json.dumps(openapi(registry), indent=1, ensure_ascii=False))
        return 0
    if a.demo == (a.folder is not None):
        ap.error("say either --demo or --folder")
    if (a.tls_cert is None) != (a.tls_key is None):
        ap.error("--tls-cert and --tls-key go together")
    if not is_this_machine(a.host) and a.tls_cert is None:
        ap.error("--host beyond this machine needs --tls-cert and --tls-key, or keep the default and put a TLS proxy on this machine in front")
    logging.basicConfig(level=a.log_level.upper(), format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    folder = demo.make_folder() if a.demo else a.folder.expanduser()
    scheme = "https" if a.tls_cert else "http"
    at = "" if a.port == (443 if a.tls_cert else 80) else f":{a.port}"
    names = ("127.0.0.1", "localhost") if is_this_machine(a.host) else (a.host,)
    own = [f"{scheme}://{n}{at}" for n in names]
    signal.signal(signal.SIGTERM, _leave)  # uvicorn passes a signal on when it is done; the made-up household still has to be deleted
    try:
        if a.reset_password:
            Auth.reset(folder / "admin")
        engine = build(folder, is_demo=a.demo, core=a.core, core_url=a.core_url, page_address=(a.allow_origin or own)[0])
        if a.what == "mcp":
            return _mcp(engine)
        _greet(engine, (a.allow_origin or own)[0], is_demo=a.demo)
        app = AdminApp(engine, frozenset((*own, *a.allow_origin)))
        _Server(uvicorn.Config(app, host=a.host, port=a.port, access_log=False, log_level="warning", ssl_certfile=a.tls_cert, ssl_keyfile=a.tls_key, server_header=False,
                               timeout_graceful_shutdown=3, proxy_headers=bool(a.proxy), forwarded_allow_ips=a.proxy or None), app).run()
    except Refused as exc:
        print(f"PROBLEM {exc} {exc.hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    finally:
        if a.demo:
            demo.remove_folder(folder)
    return 0


def _leave(sig: int, frame: FrameType | None) -> None:
    raise SystemExit(0)


def _greet(engine: Engine, address: str, *, is_demo: bool) -> None:
    print("\n  On My Say-So, admin page" + (" (demo: a made-up household, gone when this stops)" if is_demo else ""))
    if engine.auth.is_set_up:
        print(f"  {address}/\n", flush=True)
    else:
        print(f"  One-time code: {engine.auth.setup_code}\n  Open this address and choose a password:\n\n    {address}/#code={engine.auth.setup_code}\n", flush=True)


def _mcp(engine: Engine) -> int:
    """Over stdio whoever starts this can read the folder anyway, so reading needs no token. Changing does."""
    token = os.environ.get(TOKEN_ENV, "")
    reader = Caller("stdio", "a program on this computer")
    if token:
        engine.auth.bearer(token, "stdio")  # a wrong one is said at once, and not only at the first question
    serve_stdio(McpServer(engine), lambda: engine.auth.bearer(token, "stdio") if token else reader)
    return 0


if __name__ == "__main__":
    sys.exit(main())
