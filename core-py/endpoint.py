"""Part (a) of the Python reference core: the client-protocol endpoint.

The endpoint already exists in Python: ``apps/web-client`` (uvicorn, ``websockets``, ``onmysayso_protocol``, the privacy policy
of ``onmysayso_memory``) is the server the conformance suite is checked against. A second implementation would only copy it, so
this entry point reuses it and adds what a server needs: the same ``--port`` / ``--log-level`` command line a ``--server-cmd``
takes, plus ``--config PATH`` for real in-process household turns.

    python endpoint.py --port 8765 [--log-level info] [--fixture-devices]
    python endpoint.py --port 8765 --config household.json [--log-level info]
    python endpoint.py --config household.json --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem   # for other machines
    python endpoint.py --config household.json --check   # are the configured music and audiobook services really there?
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from web_client.__main__ import MAX_WS_BYTES, build_config, is_loopback
from web_client.server import Config, create_app

_CORE_PY_DIR = str(Path(__file__).resolve().parent)


def _origin(value: str) -> str:
    """The origin as a browser writes it: lowercase, and no port when it is the usual one."""
    u = urlsplit(value)
    if u.scheme not in ("http", "https") or not u.hostname or u.path not in ("", "/") or u.username is not None or u.query or u.fragment:
        raise argparse.ArgumentTypeError("an origin is http(s)://<name>, with :<port> unless it is 443 (http: 80)")
    host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
    return f"{u.scheme}://{host}" + ("" if u.port in (None, {"http": 80, "https": 443}[u.scheme]) else f":{u.port}")


def _config_from_args(args: argparse.Namespace) -> Config:
    if args.config is None:
        return build_config(args.host, args.port, [], 60.0 if args.time_scale is None else args.time_scale)
    if _CORE_PY_DIR not in sys.path:
        sys.path.insert(0, _CORE_PY_DIR)
    from household.brain import build_household_config
    from household.config import load_config

    hh_cfg = load_config(args.config)
    return build_household_config(hh_cfg, host=args.host, port=args.port, tls=args.tls_cert is not None,
                                  allow_origin=args.allow_origin)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on; anything but this machine needs --tls-cert and --tls-key")
    ap.add_argument("--tls-cert", type=Path, default=None, help="certificate chain (PEM) for the name clients connect to")
    ap.add_argument("--tls-key", type=Path, default=None, help="private key (PEM) of --tls-cert")
    ap.add_argument("--allow-origin", action="append", default=[], metavar="URL", type=_origin,
                    help="exact origin of the web page when it is reached by another name, e.g. https://core.example.org:8765, without the port when it is 443 (repeatable)")
    ap.add_argument("--time-scale", type=float, default=None, help="fixture devices only (default 60); a config sets its own")
    ap.add_argument("--log-level", default="warning", choices=("debug", "info", "warning", "error"))
    ap.add_argument("--config", type=Path, default=None, help="household JSON config path (enables real in-process brain)")
    ap.add_argument("--fixture-devices", action="store_true", help="explicitly use the mock fixture devices (default without --config)")
    ap.add_argument("--check", action="store_true", help="with --config: check that the configured services exist (read-only), then exit")
    a = ap.parse_args(argv)
    if a.check and a.config is None:
        ap.error("--check needs --config")
    if a.config is not None and (a.fixture_devices or a.time_scale is not None):
        ap.error("--config is exclusive with --fixture-devices and --time-scale (set time_scale in the config)")
    if (a.tls_cert is None) != (a.tls_key is None):
        ap.error("--tls-cert and --tls-key go together")
    if a.config is None and (a.tls_cert is not None or a.allow_origin) and is_loopback(a.host):
        ap.error("--tls-cert and --allow-origin need --config")
    if not is_loopback(a.host) and a.config is None:
        ap.error("--host beyond this machine needs --config: the fixture devices' tokens are public")
    if not is_loopback(a.host) and a.tls_cert is None:
        ap.error("--host beyond this machine needs --tls-cert and --tls-key (or keep the default and put a TLS proxy on this machine in front)")
    logging.basicConfig(level=a.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    try:
        cfg = _config_from_args(a)
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"PROBLEM {exc}", file=sys.stderr)
        if a.check:
            print("configuration has problems")
        return 1
    if a.check:
        try:
            if cfg.brain is not None:
                print(f"time zone: {cfg.brain.time_zone or 'not known by name'}")
                print(cfg.brain.web_voice_report()[1])
            problems = cfg.brain.check() if cfg.brain is not None else ["no brain is configured"]
            for problem in problems:
                print(f"PROBLEM {problem}", file=sys.stderr)
            if cfg.brain is not None and (overlaps := cfg.brain.overlap_report()):
                print(overlaps)
            print("configuration has problems" if problems else "configuration valid")
            return 1 if problems else 0
        finally:
            if cfg.brain is not None:
                asyncio.run(cfg.brain.shutdown())
    uvicorn.run(create_app(cfg), host=a.host, port=a.port, access_log=False, log_level="warning", ws_max_size=MAX_WS_BYTES,
                ssl_certfile=a.tls_cert, ssl_keyfile=a.tls_key,
                # Only a proxy on this machine is believed about who connects and whether that was encrypted.
                proxy_headers=True, forwarded_allow_ips="127.0.0.1,::1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
