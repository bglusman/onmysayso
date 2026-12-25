"""``python -m web_client`` (or ``uv run --package web-client web-client``): serve the mock and the page."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import sys

import uvicorn

from onmysayso_protocol import messages as m
from web_client.server import Config, create_app

MAX_WS_BYTES = int(m.LIMITS["max_audio_frame_bytes"]) + 1024  # uvicorn drops anything larger than this
LOOPBACK = ("localhost", "127.0.0.1", "::1")


def is_loopback(host: str) -> bool:
    if host in LOOPBACK:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def build_config(host: str, port: int, allow_origin: list[str], time_scale: float) -> Config:
    """Origins default to the page served from this host and port; a non-loopback bind needs them spelled out."""
    if not time_scale > 0:
        raise SystemExit("--time-scale must be greater than 0")
    if not allow_origin:
        if not is_loopback(host):
            raise SystemExit("binding beyond loopback needs --allow-origin (exact origin of the page, e.g. "
                             "https://studio.example.ts.net)")
        allow_origin = [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]
    return Config(allowed_origins=frozenset(allow_origin), time_scale=time_scale)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--allow-origin", action="append", default=[], help="exact Origin allowed to open /ws")
    ap.add_argument("--time-scale", type=float, default=60.0, help="timers run this many times faster")
    ap.add_argument("--log-level", default="warning", choices=("debug", "info", "warning", "error"),
                    help="level of the web_client logger (to stderr); the conformance suite runs it at info")
    a = ap.parse_args(argv)
    logging.basicConfig(level=a.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    cfg = build_config(a.host, a.port, a.allow_origin, a.time_scale)
    print(f"mock server on http://{a.host}:{a.port}/  (no models, no storage; see apps/web-client/README.md)")
    uvicorn.run(create_app(cfg), host=a.host, port=a.port, access_log=False, log_level="warning",
                ws_max_size=MAX_WS_BYTES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
