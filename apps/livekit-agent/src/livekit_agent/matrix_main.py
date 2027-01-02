"""Run the Matrix (Element Call) adapter: ``livekit-agent-matrix run`` watches the allowlisted rooms and joins calls;
``livekit-agent-matrix dm @you:server`` opens an unencrypted direct chat with a listed account to call in;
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
from pathlib import Path
from typing import Any

from onmysayso_voice.speakerid.policy import VoiceChannel
from onmysayso_voice.transport.raw_audio import DIR_ENV, expire_at_startup
from livekit_agent import matrix_rtc as rtc_rules
from onmysayso_client.people import check_people
from onmysayso_client.recording import check_recording_creatable, last_sound_words
from onmysayso_client.settings import ConfigError, secret
from livekit_agent.config import CONFIG_ENV, wake_word_status_line
from livekit_agent.matrix_call import NoKeyProvider, decide_join
from livekit_agent.matrix_client import MatrixClient, MatrixError
from livekit_agent.matrix_config import MatrixConfig, doctor_findings, load_matrix
from onmysayso_client.core_brain import CoreBrain
from livekit_agent.matrix_text import TextChats
from livekit_agent.matrix_watcher import DM_STATE_FILE, Watcher, load_dm_state, save_dm_state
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
            if e.status == 403:
                out.append(f"{room}: not joined yet: `run` accepts an invite to this room, or join it once as the agent account")
            else:
                out.append(f"FAIL {room}: cannot read the room ({e})")
            continue
        d = await decide_join(room, rtc_rules.is_encrypted(state), mcfg.allow_unencrypted_rooms, NoKeyProvider())
        power = rtc_rules.can_send_state(state, mcfg.user_id)
        out.append(f"{'' if power else 'FAIL '}{room}: {'would join' if d.join else 'would NOT join'} ({d.reason}); "
                   f"{'can' if power else 'cannot'} send {rtc_rules.CALL_MEMBER}")
    return out


def state_path_for(path: str | None) -> Path:
    """The learned-direct-rooms file: beside the site config."""
    return Path(path or os.environ[CONFIG_ENV]).resolve().parent / DM_STATE_FILE


async def make_direct_room(mcfg: MatrixConfig, client: MatrixClient, invitee: str, state_path: Path) -> str:
    """Open a new UNENCRYPTED direct chat with a listed account (Element X creates its own direct chats encrypted, which the
    agent cannot join a call in) and remember it, so the running agent treats it as allowed."""
    if invitee.lower() not in {u.lower() for u in mcfg.accept_dm_from}:
        raise ConfigError(f"{invitee} is not in matrix.accept_dm_from")
    room = await client.create_direct_room(invitee)
    if rtc_rules.is_encrypted(await client.room_state(room)):
        raise MatrixError(f"the homeserver made {room} encrypted by default: calls there cannot be joined")
    dm, explained = load_dm_state(state_path)
    save_dm_state(state_path, [*dm, room], explained)
    return room


def recording_line(require: bool = False, cfg: Any = None) -> str:
    """The preflight line for call recording: ``ok`` or ``FAIL`` (a deploy that needs a recorded trial passes ``require``)."""
    try:
        status = check_recording(require=require, cfg=cfg)
        if status.enabled:
            check_recording_creatable(os.environ[DIR_ENV].strip())
            return f"ok   {status.line}; {last_sound_words(os.environ[DIR_ENV].strip())}"
        return f"ok   {status.line}"
    except ConfigError as e:
        return f"FAIL {e}"


def text_chats(cfg: Any, mcfg: MatrixConfig, client: MatrixClient) -> TextChats | None:
    """Typed messages are turns too, when the core is the brain (the other brain has no account to attest)."""
    if cfg.brain != "core":
        return None
    token = secret(cfg.core.token_env) or ""  # build_core has already refused to start without it
    return TextChats(client, mcfg.user_id, cfg.participants, lambda room: CoreBrain(cfg.core, token, room=room, satellite_kind="matrix_chat"))


async def _watch(cfg: Any, mcfg: MatrixConfig, client: MatrixClient, path: str | None) -> int:
    await Watcher(cfg, mcfg, client, build_core, state_path=state_path_for(path), text=text_chats(cfg, mcfg, client)).run()
    return 0


async def _run(mode: str, path: str | None, require_recording: bool = False, invitee: str | None = None) -> int:
    cfg, mcfg = load_matrix(path)
    if mode != "dm":
        build_core(cfg)  # a missing token or unusable voice profiles stops the start, not the first call
    client = MatrixClient(mcfg.homeserver_url, secret(mcfg.access_token_env) or "",
                          extra_hosts=[mcfg.jwt_service_url] if mcfg.jwt_service_url else [])
    try:
        if mode == "dm":
            if not invitee:
                raise ConfigError("dm needs the account to invite: livekit-agent-matrix dm @name:server")
            print(f"created {await make_direct_room(mcfg, client, invitee, state_path_for(path))}: accept the invite in Element, then call")
            return 0
        if mode == "check":
            lines = await check(mcfg, client)
            lines.append(f"ok   {wake_word_status_line(cfg)}")
            if cfg.people is not None:
                try:
                    lines.append(f"ok   {check_people(cfg.people, channel=VoiceChannel.CALL)}")
                except ConfigError as e:
                    lines.append(f"FAIL {e}")
            lines.append(recording_line(require_recording, cfg))
            print("\n".join(lines))
            return 1 if any(x.startswith("FAIL") for x in lines) else 0
        export_worker_env(cfg)
        wake_line = wake_word_status_line(cfg)
        if cfg.wake_word == "off" or any(m == "off" for m in cfg.wake_word_rooms.values()):
            logging.getLogger("livekit_agent.matrix").warning("%s", wake_line)
        else:
            logging.getLogger("livekit_agent.matrix").info("%s", wake_line)
        check_recording(require=require_recording, cfg=cfg, create=True)
        return await run_until_signal(_watch(cfg, mcfg, client, path))
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    p.add_argument("mode", choices=["run", "check", "dm"])
    p.add_argument("account", nargs="?", default=None, help="dm: the listed account (@name:server) to open an unencrypted chat with")
    p.add_argument("--config", default=None, help="site config (default $LIVEKIT_AGENT_CONFIG)")
    p.add_argument("--require-recording", action="store_true",
                   help="refuse to start (run) or FAIL (check) unless whole-call recording is on")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    expire_at_startup(os.environ.get("ONMYSAYSO_RAW_AUDIO_DIR"))
    try:
        sys.exit(asyncio.run(_run(a.mode, a.config, a.require_recording, a.account)))
    except (ConfigError, MatrixError) as e:
        sys.exit(str(e))
    except KeyboardInterrupt:  # only before the loop's own handlers are installed
        sys.exit(0)


if __name__ == "__main__":
    main()
