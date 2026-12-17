"""Part (a) of the Python reference core: the client-protocol endpoint.

The endpoint already exists in Python: ``apps/web-client`` (uvicorn, ``websockets``, ``librarian_protocol``, the privacy policy
of ``librarian_memory``) is the server the conformance suite is checked against. A second implementation would only copy it, so
this entry point reuses it and adds what a server needs: the same ``--port`` / ``--log-level`` command line a ``--server-cmd``
takes.

    python endpoint.py --port 8765 [--log-level info]
"""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn
from web_client.__main__ import MAX_WS_BYTES, build_config
from web_client.server import create_app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--time-scale", type=float, default=60.0)
    ap.add_argument("--log-level", default="warning", choices=("debug", "info", "warning", "error"))
    a = ap.parse_args(argv)
    logging.basicConfig(level=a.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    cfg = build_config("127.0.0.1", a.port, [], a.time_scale)
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=a.port, access_log=False, log_level="warning", ws_max_size=MAX_WS_BYTES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
