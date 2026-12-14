"""Run: OMLX_API_KEY=... python -m ha_voice_shim [--host IP] [--port 11500]."""

from __future__ import annotations

import argparse
import logging
import os

from ha_voice_shim.server import omlx_upstream, serve


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.environ.get("SHIM_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("SHIM_PORT", "11500")))
    p.add_argument("--omlx", default=os.environ.get("OMLX_BASE", "http://127.0.0.1:18090"))
    p.add_argument("--model", default=os.environ.get("LIBRARIAN_MODEL", "Qwen4-35B-A3B-4bit"))
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    srv = serve(a.host, a.port, omlx_upstream(a.omlx, os.environ.get("OMLX_API_KEY") or None), a.model)
    logging.info("ha-voice-shim on %s:%s -> %s model %s", a.host, a.port, a.omlx, a.model)
    srv.serve_forever()


if __name__ == "__main__":
    main()
