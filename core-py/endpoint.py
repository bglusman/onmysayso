"""Part (a) of the Python reference core: the client-protocol endpoint.

The endpoint already exists in Python: ``apps/web-client`` (uvicorn, ``websockets``, ``librarian_protocol``, the privacy policy
of ``librarian_memory``) is the server the conformance suite is checked against. A second implementation would only copy it, so
this entry point reuses it and adds what a server needs: the same ``--port`` / ``--log-level`` command line a ``--server-cmd``
takes, plus ``--config PATH`` for real in-process household turns.

    python endpoint.py --port 8765 [--log-level info] [--fixture-devices]
    python endpoint.py --port 8765 --config household.json [--log-level info]
    python endpoint.py --config household.json --check   # are the configured music and audiobook services really there?
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn
from web_client.__main__ import MAX_WS_BYTES, build_config
from web_client.server import Config, create_app

_CORE_PY_DIR = str(Path(__file__).resolve().parent)


def _config_from_args(args: argparse.Namespace) -> Config:
    if args.config is None:
        return build_config("127.0.0.1", args.port, [], 60.0 if args.time_scale is None else args.time_scale)
    if _CORE_PY_DIR not in sys.path:
        sys.path.insert(0, _CORE_PY_DIR)
    from household.brain import build_household_config
    from household.config import load_config

    hh_cfg = load_config(args.config)
    return build_household_config(hh_cfg, host="127.0.0.1", port=args.port)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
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
    logging.basicConfig(level=a.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    cfg = _config_from_args(a)
    if a.check:
        problems = cfg.brain.check() if cfg.brain is not None else ["no brain is configured"]
        for problem in problems:
            print(f"PROBLEM {problem}", file=sys.stderr)
        print("configuration has problems" if problems else "configuration valid")
        return 1 if problems else 0
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=a.port, access_log=False, log_level="warning", ws_max_size=MAX_WS_BYTES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
