"""Run the Matrix (Element Call) adapter: ``livekit-agent-matrix run`` watches the allowlisted rooms and joins calls;
``livekit-agent-matrix check`` reads what it would do (account, SFU, per-room encryption and power level) without joining.
Site config: ``LIVEKIT_AGENT_CONFIG`` (a ``[matrix]`` section beside the rest); the token from the variable it names."""

from __future__ import annotations

import os
import argparse
import asyncio
import logging
import signal
import sys
from collections.abc import Coroutine
from typing import Any

from librarian_voice.transport.raw_audio import expire_at_startup
from livekit_agent import matrix_rtc as rtc_rules
from livekit_agent.config import ConfigError, secret
from livekit_agent.matrix_call import NoKeyProvider, decide_join
from livekit_agent.matrix_client import MatrixClient, MatrixError
from livekit_agent.matrix_config import MatrixConfig, doctor_findings, load_matrix
from livekit_agent.matrix_watcher import Watcher
from livekit_agent.room_agent import build_core, check_recording, export_worker_env


async def run_until_signal(work: Coroutine[Any, Any, int]) -> int:
    """Run ``work``; SIGTERM or SIGINT cancels it so its ``finally`` blocks run (the watcher clears its call memberships).
    Returns 0 after a signal."""
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(work)
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    try:
        return await task
    except asyncio.CancelledError:
        return 0
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)


async def check(mcfg: MatrixConfig, client: MatrixClient) -> list[str]:
    """Report lines; a line starting FAIL means the adapter cannot work as configured."""
    try:
        delayed: bool | None = await client.supports_delayed_events()
    except MatrixError:
        delayed = None
    out = list(doctor_findings(mcfg, delayed))
    who = await client.whoami()
    if who.get("user_id") != mcfg.user_id:
        out.append("FAIL the access token belongs to a different account than matrix.user_id")
    if who.get("device_id") != mcfg.device_id:
        out.append("FAIL the access token belongs to a different device than matrix.device_id")
    if mcfg.sfu_url:
        out.append("ok   SFU taken from matrix.sfu_url (homeserver discovery skipped)")
    else:
        transports = await client.rtc_transports()
        out.append(f"{'ok  ' if transports else 'FAIL'} SFU transports advertised: {len(transports)}")
    for room in mcfg.rooms:
        try:
            state = await client.room_state(room)
        except MatrixError as e:
            note = "not joined yet: `run` accepts an invite to this room, or join it once as the agent account" if e.status == 403 \
                else f"FAIL cannot read the room ({e})"
            out.append(f"{room}: {note}")
            continue
        d = await decide_join(room, rtc_rules.is_encrypted(state), mcfg.allow_unencrypted_rooms, NoKeyProvider())
        power = rtc_rules.can_send_state(state, mcfg.user_id)
        out.append(f"{room}: {'would join' if d.join else 'would NOT join'} ({d.reason}); "
                   f"{'can' if power else 'FAIL cannot'} send {rtc_rules.CALL_MEMBER}")
    return out


def recording_line(require: bool = False, cfg: Any = None) -> str:
    """The preflight line for call recording: ``ok`` or ``FAIL`` (a deploy that needs a recorded trial passes ``require``)."""
    try:
        return f"ok   {check_recording(require=require, cfg=cfg).line}"
    except ConfigError as e:
        return f"FAIL {e}"


async def _watch(cfg: Any, mcfg: MatrixConfig, client: MatrixClient) -> int:
    await Watcher(cfg, mcfg, client, build_core).run()
    return 0


async def _run(mode: str, path: str | None, require_recording: bool = False) -> int:
    cfg, mcfg = load_matrix(path)
    build_core(cfg)  # a missing token or unusable voice profiles stops the start, not the first call
    client = MatrixClient(mcfg.homeserver_url, secret(mcfg.access_token_env) or "",
                          extra_hosts=[mcfg.jwt_service_url] if mcfg.jwt_service_url else [])
    try:
        if mode == "check":
            lines = await check(mcfg, client)
            lines.append(recording_line(require_recording, cfg))
            print("\n".join(lines))
            return 1 if any(x.startswith("FAIL") for x in lines) else 0
        export_worker_env(cfg)
        check_recording(require=require_recording, cfg=cfg)
        return await run_until_signal(_watch(cfg, mcfg, client))
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    p.add_argument("mode", choices=["run", "check"])
    p.add_argument("--config", default=None, help="site config (default $LIVEKIT_AGENT_CONFIG)")
    p.add_argument("--require-recording", action="store_true",
                   help="refuse to start (run) or FAIL (check) unless whole-call recording is on")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    expire_at_startup(os.environ.get("LIBRARIAN_RAW_AUDIO_DIR"))
    try:
        sys.exit(asyncio.run(_run(a.mode, a.config, a.require_recording)))
    except (ConfigError, MatrixError) as e:
        sys.exit(str(e))
    except KeyboardInterrupt:  # only before the loop's own handlers are installed
        sys.exit(0)


if __name__ == "__main__":
    main()
