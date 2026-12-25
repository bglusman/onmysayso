"""Run: OMLX_API_KEY=... python -m ha_voice_shim [--host IP] [--port 11500].

Fast path (route each new utterance, run confident skills without the LLM): SHIM_ROUTER_MODE hedged (default) |
hosted | local | off (off = every utterance goes to the LLM, as before the fast path). Credentials are read from the
environment (OPENCODE_GO_API_KEY or OPENCODE_API_KEY, HOME_ASSISTANT_TOKEN and HOME_ASSISTANT_URL, OMLX_API_KEY)
and never printed.

SHIM_ROUTER jev-hedged (default) | gemini-choice: the tuned Gemini Decision 2 choice router alone with a 400 ms
budget (a timeout or error sends the turn to the LLM); private and off-the-record turns still route locally.

Timers: SHIM_TIMER_DB (sqlite file) and the announcement targets SHIM_ANNOUNCE_NOTIFY (notify.<service>) and/or
SHIM_ANNOUNCE_TTS_ENGINE + SHIM_ANNOUNCE_MEDIA_PLAYER (tts.speak); see the README.

Identity tiers (SHIM_IDENTITY_MODE off changes nothing, except that SHIM_DEVICE_PROFILE shared or child still decides the
device's tier; applies with SHIM_ROUTER_MODE off too): SHIM_IDENTITY_MODE off | learn |
enforce, SHIM_DEVICE_PROFILE personal | shared | child, SHIM_DEGRADE_ON_NON_ADULT, SHIM_DEGRADE_ON_NON_OWNER (needs
SHIM_IDENTITY_OWNER), SHIM_RAISE_ON_ADULT_MATCH (each 1/0, default 0), SHIM_UNKNOWN_VOICE restrict | device_default,
SHIM_DEVICE_ID (names this device in ledger keys and logs), SHIM_IDENTITY_PROFILES (the .npz profile store, outside
any git checkout, for the label-to-role map), SHIM_IDENTITY_LOG (decision records, no text), SHIM_IDENTITY_THRESHOLD (default 0.5, keep equal to the STT-side step's). learn applies no voice
restriction and only logs what enforce would do. The second factor is enforced only for spoken "use Gemini"/"tell everyone" and
private memory_search (none is wired yet, so those are refused unless the device itself makes the turn an adult); locks,
purchases and hosted audio are unreachable via the allowlist, not gated. SHIM_DEGRADE_ON_NON_OWNER needs SHIM_IDENTITY_OWNER to
name a loaded profile or startup fails. Thresholds: SHIM_IDENTITY_THRESHOLD/MARGIN/MIN_SECONDS/SHORT_SECONDS/SHORT_BONUS (finite
numbers; keep equal on the STT side via Policy.from_env). SHIM_DEVICE_ID is one value per shim process, not per satellite. Not wired:
restore_via_factor and the STT-side feeder; do not rely on per-satellite profiles, HA local intents or the HA system prompt.

Hermes fall-through (off unless HERMES_API_URL is set): a turn starting "ask Hermes" (or a phrase in HERMES_TRIGGERS,
comma-separated) is answered by Hermes's voice agent: HERMES_API_URL is its API root, HERMES_API_KEY its bearer key
(environment only), HERMES_TIMEOUT seconds (default 15) before falling back to the local model with a spoken notice.
"""

from __future__ import annotations

import argparse
import logging
import os

from typing import TYPE_CHECKING

from ha_voice_shim.hermes import HermesBackend, parse_prefixes
from ha_voice_shim.server import hermes_upstream, omlx_upstream, serve

if TYPE_CHECKING:
    from ha_voice_shim.identity import IdentityRuntime


def _identity_runtime() -> "IdentityRuntime | None":
    from pathlib import Path

    from onmysayso_voice.speakerid.access import DecisionLog, DeviceProfile, IdentityConfig, IdentityMode
    from onmysayso_voice.speakerid.ledger import IdentityLedger
    from onmysayso_voice.speakerid.policy import Policy, ProfileStore

    from ha_voice_shim.identity import IdentityRuntime

    cfg = IdentityConfig.from_env()
    if cfg.mode == IdentityMode.OFF and cfg.device_profile == DeviceProfile.PERSONAL:
        return None  # the shipped default: no ledger, no store, no log, behaviour exactly as before
    if cfg.mode == IdentityMode.OFF:  # the device profile alone decides: no ledger, no store, no log
        return IdentityRuntime(cfg, device=os.environ.get("SHIM_DEVICE_ID", ""))
    profiles = os.environ.get("SHIM_IDENTITY_PROFILES")
    roles = ProfileStore.load(Path(profiles)).roles if profiles else {}
    if cfg.degrade_on_non_owner and (not cfg.owner or cfg.owner not in roles):
        raise ValueError("SHIM_DEGRADE_ON_NON_OWNER needs SHIM_IDENTITY_OWNER to name a profile in SHIM_IDENTITY_PROFILES "
                         "(without an enrolled owner the switch would silently do nothing)")
    path = os.environ.get("SHIM_IDENTITY_LOG") or str(Path.home() / "ha-voice" / "logs" / "identity.jsonl")
    return IdentityRuntime(cfg, device=os.environ.get("SHIM_DEVICE_ID", ""), ledger=IdentityLedger(), roles=roles,
                           policy=Policy.from_env(),
                           decision_log=DecisionLog(path, cfg.mode))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=os.environ.get("SHIM_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("SHIM_PORT", "11500")))
    p.add_argument("--omlx", default=os.environ.get("OMLX_BASE", "http://127.0.0.1:18090"))
    p.add_argument("--model", default=os.environ.get("ONMYSAYSO_MODEL", "Qwen4-35B-A3B-4bit"))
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
    try:  # built whatever the router mode: the tier never depends on the router
        identity = _identity_runtime()
    except (ValueError, OSError) as e:  # a malformed setting: say which, do not start half-configured
        raise SystemExit(f"identity: {e}") from e
    if fast is not None:
        fast.identity = identity
    elif identity is not None:
        logging.info("identity %s applies with the fast path off (device profile %s)", identity.cfg.mode.value,
                     identity.cfg.device_profile.value)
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
    srv = serve(a.host, a.port, omlx_upstream(a.omlx, os.environ.get("OMLX_API_KEY") or None), a.model, fast, hermes, identity)
    logging.info("ha-voice-shim on %s:%s -> %s model %s router=%s/%s hermes=%s", a.host, a.port, a.omlx, a.model,
                 a.router, a.router_mode, "on" if hermes else "off")
    srv.serve_forever()


if __name__ == "__main__":
    main()
