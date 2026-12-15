"""Run: OMLX_API_KEY=... python -m ha_voice_shim [--host IP] [--port 11500].

Fast path (route each new utterance, run confident skills without the LLM): SHIM_ROUTER_MODE hedged (default) |
hosted | local | off (off = every utterance goes to the LLM, as before the fast path). Credentials are read from the
environment (OPENCODE_GO_API_KEY or OPENCODE_API_KEY, HOME_ASSISTANT_TOKEN and HOME_ASSISTANT_URL, OMLX_API_KEY)
and never printed.
"""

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
    p.add_argument("--router-mode", choices=["hedged", "hosted", "local", "off"],
                   default=os.environ.get("SHIM_ROUTER_MODE", "hedged"))
    p.add_argument("--router-timeout", type=float, default=float(os.environ.get("SHIM_ROUTER_TIMEOUT", "1.5")),
                   help="hedged: seconds to wait for hosted Jev (the demo's default)")
    p.add_argument("--route-log", default=os.environ.get("SHIM_ROUTE_LOG") or None,
                   help="decision log (default ~/ha-voice/logs/route.jsonl)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fast = None
    if a.router_mode != "off":
        from ha_voice_shim.fastpath import build_fastpath
        fast = build_fastpath(a.router_mode, timeout=a.router_timeout, omlx_base=a.omlx, model=a.model,
                              log_path=a.route_log)
    srv = serve(a.host, a.port, omlx_upstream(a.omlx, os.environ.get("OMLX_API_KEY") or None), a.model, fast)
    logging.info("ha-voice-shim on %s:%s -> %s model %s router=%s", a.host, a.port, a.omlx, a.model, a.router_mode)
    srv.serve_forever()


if __name__ == "__main__":
    main()
