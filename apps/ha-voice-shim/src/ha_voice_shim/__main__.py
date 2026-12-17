"""Run: OMLX_API_KEY=... python -m ha_voice_shim [--host IP] [--port 11500].

Fast path (route each new utterance, run confident skills without the LLM): SHIM_ROUTER_MODE hedged (default) |
hosted | local | off (off = every utterance goes to the LLM, as before the fast path). Credentials are read from the
environment (OPENCODE_GO_API_KEY or OPENCODE_API_KEY, HOME_ASSISTANT_TOKEN and HOME_ASSISTANT_URL, OMLX_API_KEY)
and never printed.

SHIM_ROUTER jev-hedged (default) | gemini-choice: the tuned Gemini Decision 2 choice router alone with a 400 ms
budget (a timeout or error sends the turn to the LLM); private and off-the-record turns still route locally.

Timers: SHIM_TIMER_DB (sqlite file) and the announcement targets SHIM_ANNOUNCE_NOTIFY (notify.<service>) and/or
SHIM_ANNOUNCE_TTS_ENGINE + SHIM_ANNOUNCE_MEDIA_PLAYER (tts.speak); see the README.

Hermes fall-through (off unless HERMES_API_URL is set): a turn starting "ask Hermes" (or a phrase in HERMES_TRIGGERS,
comma-separated) is answered by Hermes's voice agent: HERMES_API_URL is its API root, HERMES_API_KEY its bearer key
(environment only), HERMES_TIMEOUT seconds (default 15) before falling back to the local model with a spoken notice.
"""

from __future__ import annotations

import argparse
import logging
import os

from ha_voice_shim.hermes import HermesBackend, parse_prefixes
from ha_voice_shim.server import hermes_upstream, omlx_upstream, serve


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.environ.get("SHIM_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("SHIM_PORT", "11500")))
    p.add_argument("--omlx", default=os.environ.get("OMLX_BASE", "http://127.0.0.1:18090"))
    p.add_argument("--model", default=os.environ.get("LIBRARIAN_MODEL", "Qwen4-35B-A3B-4bit"))
    p.add_argument("--router-mode", choices=["hedged", "hosted", "local", "off"],
                   default=os.environ.get("SHIM_ROUTER_MODE", "hedged"))
    p.add_argument("--router", choices=["jev-hedged", "gemini-choice"],
                   default=os.environ.get("SHIM_ROUTER", "jev-hedged"),
                   help="gemini-choice: tuned Gemini choice router alone, 400 ms budget, then the LLM")
    p.add_argument("--router-timeout", type=float, default=float(os.environ.get("SHIM_ROUTER_TIMEOUT", "1.5")),
                   help="hedged: seconds to wait for hosted Jev (the demo's default)")
    p.add_argument("--route-log", default=os.environ.get("SHIM_ROUTE_LOG") or None,
                   help="decision log (default ~/ha-voice/logs/route.jsonl)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fast = None
    if a.router_mode != "off":
        from ha_voice_shim.fastpath import build_fastpath
        try:
            fast = build_fastpath(a.router_mode, timeout=a.router_timeout, omlx_base=a.omlx, model=a.model,
                                  log_path=a.route_log, router=a.router)
        except ValueError as e:  # a malformed SHIM_ANNOUNCE_* value: say which, do not start half-configured
            raise SystemExit(str(e)) from e
    hermes = None
    if os.environ.get("HERMES_API_URL"):
        if fast is None:
            logging.warning("HERMES_API_URL is set but the fast path is off: Hermes needs its privacy rules, so it is off")
        else:
            timeout = float(os.environ.get("HERMES_TIMEOUT", "15"))
            if not 0 < timeout < 3600 or not os.environ["HERMES_API_URL"].startswith(("http://", "https://")):
                raise SystemExit("HERMES_TIMEOUT must be between 0 and 3600 seconds and HERMES_API_URL an http(s) URL")
            hermes = HermesBackend(hermes_upstream(os.environ["HERMES_API_URL"], os.environ.get("HERMES_API_KEY") or None,
                                                   timeout=timeout), parse_prefixes(os.environ.get("HERMES_TRIGGERS")),
                                   timeout=timeout)
    srv = serve(a.host, a.port, omlx_upstream(a.omlx, os.environ.get("OMLX_API_KEY") or None), a.model, fast, hermes)
    logging.info("ha-voice-shim on %s:%s -> %s model %s router=%s/%s hermes=%s", a.host, a.port, a.omlx, a.model,
                 a.router, a.router_mode, "on" if hermes else "off")
    srv.serve_forever()


if __name__ == "__main__":
    main()
