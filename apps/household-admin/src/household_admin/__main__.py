"""Start the admin page, check how it can be reached, show the one-time code, or run the MCP server beside it.

    household-admin --demo                          # a made-up household, to look around
    household-admin --folder ~/my-household         # household.json, satellites/, policies/, secrets.env
    household-admin check --folder ~/my-household   # names, addresses, port and firewall check
    household-admin code --folder ~/my-household    # print the one-time pairing code (and cert fingerprint, if self-signed)
    household-admin mcp --folder ~/my-household     # tools over stdio; reading only without a token in ONMYSAYSO_ADMIN_TOKEN
    household-admin openapi                         # the description of the API
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import shlex
import signal
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from types import FrameType
from urllib.parse import urlsplit

import uvicorn

from household_admin import check, demo, mdns, ports, tls
from household_admin.auth import Auth
from household_admin.engine import Caller, Engine
from household_admin.files import write_atomic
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


def _origin_list(value: str) -> list[str]:
    if value.strip().lower() in ("", "none"):
        return []
    return [_origin(part.strip()) for part in value.split(",") if part.strip()]


def _proxy_list(value: str) -> list[str]:
    if value.strip().lower() in ("", "none"):
        return []
    out: list[str] = []
    for part in value.split(","):
        addr = part.strip()
        if not addr:
            continue
        try:
            ipaddress.ip_address(addr)
        except ValueError:
            raise argparse.ArgumentTypeError(f"proxy must be an IP address, got {addr!r}") from None
        out.append(addr)
    return out


def _flatten(groups: Sequence[Sequence[str]]) -> list[str]:
    return list(dict.fromkeys(item for group in groups for item in group))
def _core(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    if not host or not port.isdigit():
        raise argparse.ArgumentTypeError("give it as host:port, such as 127.0.0.1:8765")
    return host, int(port)


def _mdns_name(value: str) -> str:
    try:
        return mdns.normalize_name(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def build_origins(
    *,
    scheme: str,
    port: int,
    host: str,
    advertised_names: Sequence[str] = (),
    addresses: Sequence[str] = (),
    extra: Sequence[str] = (),
) -> frozenset[str]:
    """Exact allowed origins: advertised mDNS names, this host's addresses, and explicit ``--allow-origin`` entries. Nothing else."""
    at = "" if port == (443 if scheme == "https" else 80) else f":{port}"
    out: set[str] = set()
    if is_this_machine(host):
        for name in ("127.0.0.1", "localhost"):
            out.add(f"{scheme}://{name}{at}")
    else:
        for name in advertised_names:
            out.add(f"{scheme}://{name.lower()}{at}")
        out.add(f"{scheme}://localhost{at}")
        for addr in addresses:
            out.add(f"{scheme}://{mdns.format_host_for_url(addr)}{at}")
        if not is_this_machine(host) and host not in ("0.0.0.0", "::"):
            out.add(f"{scheme}://{mdns.format_host_for_url(host)}{at}")
    for origin in extra:
        out.add(origin.lower())
    return frozenset(out)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="household-admin", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("serve", "mcp", "openapi", "check", "code"), default="serve")
    ap.add_argument("--demo", action="store_true", help="a made-up household that is thrown away at the end")
    ap.add_argument("--folder", type=Path, help="the folder with household.json")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1); anything beyond this machine requires TLS (--self-signed or --tls-cert/--tls-key)")
    ap.add_argument("--port", type=int, default=ports.FALLBACK_PORT, help=f"port to listen on (default {ports.FALLBACK_PORT}; fallback port with --auto-port on LAN)")
    ap.add_argument("--auto-port", action="store_true", help="when listening on the LAN, try port 443 when allowed and free, else fall back to --port with a plain-HTTP HTTPS guide page on 80 if possible")
    ap.add_argument("--name", default=mdns.DEFAULT_NAME, type=_mdns_name, help="mDNS host name without .local (default: sayso; also advertises onmysayso.local), or 'off'")
    ap.add_argument("--tls-cert", type=Path)
    ap.add_argument("--tls-key", type=Path)
    ap.add_argument("--self-signed", action="store_true", help="make and use a self-signed certificate covering the advertised names and host addresses")
    ap.add_argument("--tls-mode", choices=("off", "self-signed"), help="TLS mode for the service unit: 'off' (loopback only) or 'self-signed' (required beyond loopback)")
    ap.add_argument("--plain-lan", action="store_true", help="refused: plain HTTP beyond this machine is not supported")
    ap.add_argument("--code-command", default="", help="exact command shown before first pairing (default: household-admin code --folder <folder>)")
    ap.add_argument("--allow-origin", action="append", default=[], type=_origin_list, metavar="URL", help="extra origin(s), comma-separated or repeatable, e.g. https://home.example.ts.net (or 'none')")
    ap.add_argument("--proxy", action="append", default=[], type=_proxy_list, metavar="ADDRESS", help="proxy IP address(es) whose forwarded headers are believed, comma-separated or repeatable (or 'none')")
    ap.add_argument("--new", action="store_true", help="for `code`: generate a new one-time pairing code in the 0600 file")
    ap.add_argument("--core", type=_core, default=("127.0.0.1", 8765), help="where the core listens, to see whether it runs")
    ap.add_argument("--core-url", default="", help="the address a new satellite is told, e.g. wss://core.example.org:8765/ws")
    ap.add_argument("--reset-password", action="store_true", help="forget the password and all apps, and start with a one-time code again")
    ap.add_argument("--json", action="store_true", help="machine-readable output for `check`")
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


ENDPOINT_NAME = "endpoint.json"


def _write_endpoint(admin_dir: Path, *, scheme: str, host: str, port: int, names: Sequence[str], tls_self_signed: bool) -> None:
    admin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {"scheme": scheme, "host": host, "port": port, "names": list(names), "tls_self_signed": tls_self_signed}
    write_atomic(admin_dir / ENDPOINT_NAME, json.dumps(payload) + "\n", mode=0o600)


def _read_endpoint(admin_dir: Path) -> dict[str, Any]:
    try:
        data = json.loads((admin_dir / ENDPOINT_NAME).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _show_code(folder: Path, *, host: str, port: int, primary_name: str, use_tls: bool, self_signed: bool, rotate: bool = False) -> int:
    admin_dir = folder / "admin"
    ep = _read_endpoint(admin_dir)
    if ep:
        use_tls = ep.get("scheme") == "https" or use_tls
        self_signed = bool(ep.get("tls_self_signed")) or self_signed
        ep_port = ep.get("port")
        if isinstance(ep_port, int) and not isinstance(ep_port, bool):
            port = ep_port
        ep_host = ep.get("host")
        if isinstance(ep_host, str) and ep_host:
            host = ep_host
        raw_names = ep.get("names")
        ep_names = [n for n in raw_names if isinstance(n, str)] if isinstance(raw_names, list) else []
    else:
        ep_names = []
    scheme = "https" if use_tls else "http"
    at = "" if port == (443 if use_tls else 80) else f":{port}"
    names = ep_names or ([mdns.fqdn(n) for n in mdns.candidate_names(primary_name)] if not is_this_machine(host) and mdns.normalize_name(primary_name) != mdns.OFF else [])
    target = names[0] if names else ("127.0.0.1" if is_this_machine(host) else host)
    cert_path = admin_dir / tls.CERT_NAME
    fp = ""
    if (self_signed or use_tls) and cert_path.is_file():
        fp = tls.cert_fingerprint(cert_path)
    if Auth.has_password(admin_dir):
        print(f"Address: {scheme}://{target}{at}/")
        if fp:
            print(f"Certificate fingerprint (SHA-256): {fp}")
            print(f"\n{tls.WARNING_EXPLANATION}")
        print("A password is already set. Use --reset-password if you forgot it.", file=sys.stderr)
        return 1
    if rotate:
        code = Auth.rotate_setup_code(admin_dir)
    else:
        code = Auth.read_setup_code(admin_dir)
        if not code:
            if Auth.is_setup_code_expired(admin_dir):
                print("The one-time code has expired. Re-run with --new to generate a fresh code.", file=sys.stderr)
            else:
                print("No one-time code is waiting. Is household-admin running?", file=sys.stderr)
            return 1
    print(f"One-time code: {code}")
    print(f"Open: {scheme}://{target}{at}/#code={code}")
    if fp:
        print(f"Certificate fingerprint (SHA-256): {fp}")
        print(f"\n{tls.WARNING_EXPLANATION}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.what == "openapi":
        print(json.dumps(openapi(registry), indent=1, ensure_ascii=False))
        return 0
    if (a.tls_cert is None) != (a.tls_key is None):
        ap.error("--tls-cert and --tls-key go together")
    use_self_signed = bool(a.self_signed or a.tls_mode == "self-signed")
    if use_self_signed and a.tls_cert is not None:
        ap.error("choose either --self-signed or --tls-cert/--tls-key, not both")
    use_tls = bool(use_self_signed or a.tls_cert is not None)
    allow_origins = _flatten(a.allow_origin)
    proxies = _flatten(a.proxy)
    if a.plain_lan:
        ap.error("--plain-lan is not allowed: plain HTTP beyond this machine is disabled; use --self-signed, --tls-cert/--tls-key, or keep --host 127.0.0.1 behind a TLS proxy")

    if a.what == "check":
        report = check.run_check(
            host=a.host,
            port=a.port,
            auto_port=a.auto_port and not is_this_machine(a.host),
            primary_name=a.name,
            use_tls=use_tls,
            self_signed=use_self_signed,
            tls_cert=a.tls_cert,
            folder=a.folder.expanduser() if a.folder else None,
        )
        print(json.dumps(report.as_dict(), indent=2) if a.json else check.format_report(report), end="")
        return 0

    if a.what == "code":
        if a.folder is None:
            ap.error("say --folder")
        try:
            return _show_code(a.folder.expanduser(), host=a.host, port=a.port, primary_name=a.name, use_tls=use_tls, self_signed=use_self_signed, rotate=a.new)
        except Refused as exc:
            print(f"PROBLEM {exc} {exc.hint}", file=sys.stderr)
            return 1

    if a.demo == (a.folder is not None):
        ap.error("say either --demo or --folder")
    if not is_this_machine(a.host) and not use_tls:
        ap.error("--host beyond this machine requires TLS (--tls-cert/--tls-key or --self-signed), or keep the default 127.0.0.1 behind a TLS proxy")
    logging.basicConfig(level=a.log_level.upper(), format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    # A trial start says the same things as a real one; its warnings would only confuse whoever reads this app's own log.
    logging.getLogger("household").setLevel(logging.ERROR)
    logging.getLogger("core_py").setLevel(logging.ERROR)
    folder = demo.make_folder() if a.demo else a.folder.expanduser()
    lan = not is_this_machine(a.host)
    scheme = "https" if use_tls else "http"
    addresses = mdns.local_addresses() if lan else ["127.0.0.1", "localhost"]
    adv = mdns.Advertisement(mdns.OFF, [])
    redirect: ports.RedirectServer | None = None
    signal.signal(signal.SIGTERM, _leave)  # uvicorn passes a signal on when it is done; the made-up household still has to be deleted
    try:
        if a.what != "mcp" and a.auto_port and lan:
            chosen_port = ports.pick_port(a.host, tls=use_tls, fallback=a.port).port
        else:
            chosen_port = a.port
        if a.what != "mcp" and lan and not a.demo and mdns.normalize_name(a.name) != mdns.OFF:
            adv = mdns.start_advertising(a.name, port=chosen_port, tls=use_tls, addresses=addresses)
            if adv.error:
                logging.getLogger("household_admin").warning("mDNS advertisement unavailable: %s", adv.error)
        cert_file, key_file, fingerprint = a.tls_cert, a.tls_key, ""
        if a.what != "mcp" and use_self_signed:
            stable = [a.host] if (lan and a.host not in ("0.0.0.0", "::")) else []
            made = tls.ensure_self_signed(folder / "admin", names=adv.names, addresses=addresses, stable_ips=stable)
            cert_file, key_file, fingerprint = made.cert_path, made.key_path, made.fingerprint
        origins = build_origins(scheme=scheme, port=chosen_port, host=a.host, advertised_names=adv.names, addresses=addresses, extra=allow_origins)
        http_hosts = {urlsplit(o).netloc.lower() for o in origins if o.startswith("http://")}
        https_hosts = {urlsplit(o).netloc.lower() for o in origins if o.startswith("https://")}
        if overlap := sorted(http_hosts & https_hosts):
            ap.error(f"cannot allow both http and https for {', '.join(overlap)}: Secure cookies would be dropped")
        at = "" if chosen_port == (443 if use_tls else 80) else f":{chosen_port}"
        primary_url = (allow_origins[0] if allow_origins else (f"{scheme}://{adv.names[0]}{at}" if adv.names else f"{scheme}://127.0.0.1{at}"))
        if a.reset_password:
            Auth.reset(folder / "admin")
        engine = build(folder, is_demo=a.demo, core=a.core, core_url=a.core_url, page_address=primary_url)
        if a.what == "mcp":
            return _mcp(engine)
        if not a.demo:
            _write_endpoint(folder / "admin", scheme=scheme, host=a.host, port=chosen_port, names=adv.names, tls_self_signed=use_self_signed)
        if lan and chosen_port != 80:
            bare_hosts = frozenset({*(n.lower() for n in adv.names), "localhost", *(addr.lower() for addr in addresses)})
            candidate = ports.RedirectServer(a.host, allowed_hosts=bare_hosts, target_scheme=scheme, target_port=chosen_port)
            if candidate.start():
                redirect = candidate
            elif candidate.error:
                logging.getLogger("household_admin").info("port 80 HTTPS guide page not started: %s", candidate.error)
        code_cmd = a.code_command or f"household-admin code --folder {shlex.quote(str(folder))}"
        _greet(engine, primary_url, is_demo=a.demo, adv=adv, tls_on=use_tls, fingerprint=fingerprint, lan=lan, guide_80=redirect is not None, code_cmd=code_cmd)
        app = AdminApp(engine, origins, tls_self_signed=use_self_signed, code_command=code_cmd)
        _Server(uvicorn.Config(app, host=a.host, port=chosen_port, access_log=False, log_level="warning", ssl_certfile=cert_file, ssl_keyfile=key_file, server_header=False,
                               timeout_graceful_shutdown=3, proxy_headers=bool(proxies), forwarded_allow_ips=proxies or None), app).run()
    except Refused as exc:
        print(f"PROBLEM {exc} {exc.hint}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"PROBLEM {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    finally:
        if redirect is not None:
            redirect.stop()
        adv.stop()
        if a.demo:
            demo.remove_folder(folder)
    return 0


def _leave(sig: int, frame: FrameType | None) -> None:
    raise SystemExit(0)


def _greet(
    engine: Engine,
    address: str,
    *,
    is_demo: bool,
    adv: mdns.Advertisement,
    tls_on: bool,
    fingerprint: str,
    lan: bool,
    guide_80: bool,
    code_cmd: str = "",
) -> None:
    print("\n  On My Say-So, admin page" + (" (demo: a made-up household, gone when this stops)" if is_demo else ""))
    if engine.auth.is_set_up:
        print(f"  {address}/\n", flush=True)
    elif is_demo:
        print(f"  One-time code: {engine.auth.setup_code}\n  Open this address and choose a password:\n\n    {address}/#code={engine.auth.setup_code}\n", flush=True)
    else:
        print(f"  {address}/\n  To pair, run in a shell on this computer:\n    {code_cmd}\n", flush=True)
    if adv.names:
        print(f"  Advertised via {adv.backend}: {', '.join(adv.names)}" + (" (port 80 shows an HTTPS guide page)" if guide_80 else ""), flush=True)
        for c in adv.claims:
            if c.taken and c.ok:
                print(f"  Note: {mdns.fqdn(c.requested)} was taken on this network; using {c.host}.", flush=True)
    if fingerprint:
        print(f"  Certificate fingerprint (SHA-256): {fingerprint}\n  {tls.WARNING_EXPLANATION}\n", flush=True)
    elif lan and not tls_on:
        print("  Warning: plain HTTP on the home network. Anyone who observes or tampers with traffic can act as the owner and capture your password, session cookie, tokens, satellite keys, and settings.\n", flush=True)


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
