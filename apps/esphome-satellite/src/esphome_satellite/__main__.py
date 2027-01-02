"""``esphome-satellite``: On My Say-So on an ESPHome voice device.

    esphome-satellite check    connect to the device, the core and the speech servers (does not listen, makes no sound)
    esphome-satellite run      talk to it (Ctrl-C ends)
    esphome-satellite learn NAME --role adult|teen|child FILE...   learn a voice from recordings, for [people]
    esphome-satellite who FILE...                                  how much a recording is like each voice
    esphome-satellite replay CALL_DIR [--requests DIR]             what this version makes of a saved recording (nothing is carried out)
    esphome-satellite record-room --minutes N --out DIR            record background room noise (N at most 10) to an owner-only WAV
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import signal
import sys
from pathlib import Path

from aioesphomeapi.client import APIClient
from aioesphomeapi.core import APIConnectionError
from onmysayso_protocol.messages import room_name_problem
from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.playback import is_audio_input_format
from onmysayso_client.recording import check_recording_creatable, check_recording_env
from onmysayso_client.settings import ConfigError, secret
from onmysayso_client.wyoming_client import WyomingError, WyomingSynthesizer, WyomingTranscriber
from esphome_satellite.config import Config, load_config
from esphome_satellite.device import CONNECT_S, ipv4_address, local_address
from esphome_satellite.loudspeaker import ComputerSpeaker
from onmysayso_client.people import check_people, learn_voice, who
from onmysayso_voice.speakerid.embedders import front_end
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, find_collisions
from onmysayso_voice.transport.raw_audio import DIR_ENV, recording_env
from esphome_satellite.record_room import record_room
from esphome_satellite.replay import load_requests, load_runs, replay
from esphome_satellite.session import CORE_PROBLEMS, Session, SileroFrames


async def check(cfg: Config) -> int:
    bad = 0

    def report(ok: bool, what: str) -> None:
        nonlocal bad
        bad += not ok
        print(("ok       " if ok else "PROBLEM  ") + what)

    if problem := room_name_problem(cfg.room):
        print(f"note     [room] name of {cfg.core.device_id}: {problem}")

    try:
        address = await ipv4_address(cfg.host, cfg.port)
    except OSError:
        print(f"PROBLEM  no device named {cfg.host} on the network")
        return 1
    client = APIClient(address, cfg.port, None, noise_psk=secret(cfg.key_env), client_info="onmysayso-check")
    try:
        async with asyncio.timeout(CONNECT_S):
            await client.connect(login=True)
            info = await client.device_info()
            words = await client.get_voice_assistant_configuration(CONNECT_S)
        report(bool(info.voice_assistant_feature_flags & 4), f"device {info.name}, firmware {info.project_version or info.esphome_version}")
        ids = [w.id for w in words.available_wake_words]
        if ids:
            report(set(cfg.wake_words) <= set(ids),
                   f"wake words it has: {', '.join(ids)}; in use: {', '.join(words.active_wake_words) or 'none (button only)'}")
            if not words.active_wake_words:
                print("note     wake words are off on the device (button only)")
        else:  # it lists them only to the client that holds its voice channel, which this check never takes
            print("note     its wake words can be read only while `run` holds the device")
        print("         it will fetch replies from " + await local_address(address, cfg.port))
        if cfg.key_env is None:
            print("note     the connection to the device is not encrypted")
    except (APIConnectionError, OSError, TimeoutError) as e:
        report(False, f"cannot reach the device at {cfg.host}: {type(e).__name__}")
    finally:
        await client.disconnect(force=True)
    if cfg.speaker is not None:
        try:
            report(True, f"replies are spoken on this computer: {ComputerSpeaker(cfg.speaker).check()}")
        except (OSError, ValueError) as e:
            report(False, f"[reply] speaker {cfg.speaker!r}: {e}")
    try:
        SileroFrames(cfg)
        report(True, "voice activity model")
    except ConfigError as e:
        report(False, str(e))
    try:
        env = recording_env(cfg.recording, os.environ)
        on = check_recording_env(env, log=logging.getLogger("esphome_satellite")).enabled
        if on:
            check_recording_creatable(env[DIR_ENV].strip())
        report(True, "recording is ON" if on else "recording is off")
    except ConfigError as e:
        report(False, str(e))
    if cfg.people is not None:
        try:
            report(True, check_people(cfg.people))
            store = ProfileStore.load(cfg.people.profiles, reads=front_end(cfg.people.model))
            for c in find_collisions(store, Policy(threshold=cfg.people.threshold, margin=cfg.people.margin), names={*cfg.people.accounts, *cfg.people.newcomers}):
                if c.kind == "indistinguishable":
                    report(False, f"voices {c.a} and {c.b} cannot be told apart ({c.a_as_b:.0%}/{c.b_as_a:.0%} confused)")
                else:
                    print(f"note     voices {c.a} and {c.b} sound close ({c.a_as_b:.0%}/{c.b_as_a:.0%} confused); I will ask who it is when unsure")
        except ConfigError as e:
            report(False, str(e))
    if format_sources := [s for s in cfg.playback.sources if is_audio_input_format(s)]:
        if any(s.startswith("media_player.") for s in cfg.playback.sources):
            print(f"note     [while_playing] {', '.join(format_sources)} can stay on a constant PCM value; when every readable "
                  "media_player says paused, idle, standby or off, PCM alone does not turn playback mode on; "
                  "a player saying on, other formats and an unavailable player still do")
        else:
            print(f"note     [while_playing] {', '.join(format_sources)} can stay on a constant PCM value (weak evidence that a TV is on); "
                  "add a media_player source if available")
    playing: list[bool] = []
    if (token := secret(cfg.core.token_env)) is None:
        report(False, f"set {cfg.core.token_env} in the environment (this device's own token)")
    else:
        heard_state = asyncio.Event()

        def on_playback(on: bool) -> None:
            playing.append(on)
            heard_state.set()

        brain = CoreBrain(cfg.core, token, room=cfg.room, watch=cfg.playback.sources, on_playback=on_playback)
        try:
            problem = await brain.ensure_connected(cfg.account)
            if problem is None and cfg.playback.sources:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(heard_state.wait(), 0.5)
        finally:
            await brain.close()
        report(problem is None, "the core knows this device and its account" if problem is None else
               f"{CORE_PROBLEMS.get(problem, problem)} at {cfg.core.url}")
    if cfg.playback.behavior == "button" and cfg.playback.sources:
        src = ", ".join(cfg.playback.sources)
        if playing and playing[-1]:
            print(f"note     wake words are off because of {src} (playback mode: button)")
        else:
            print(f"note     playback mode (button) turns wake words off while {src} plays")
    try:
        if cfg.tts is None:
            print("note     no speech server at home: only the hosted voice speaks, and it is not tried here")
        else:
            tts = WyomingSynthesizer(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)
            report(bool(b"".join([c async for c in tts.synthesize_pcm("Ready.")])), "text to speech answers")
        await WyomingTranscriber(cfg.stt.host, cfg.stt.port, language=cfg.stt_language).transcribe(bytes(32000))
        report(True, "speech to text answers")
    except WyomingError as e:
        report(False, str(e))
    return 1 if bad else 0


async def run(cfg: Config) -> None:
    last = ""

    def show() -> None:
        nonlocal last
        if (line := session.state_line()) != last:
            last = line
            print(line, flush=True)

    session = Session(cfg, on_change=show)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, session.quit)
    await session.run()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="esphome-satellite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="TOML file (default: $ESPHOME_SATELLITE_CONFIG or ~/.config/onmysayso/esphome-satellite.toml)")
    ap.add_argument("-v", "--verbose", action="store_true", help="log what happens (never what is said)")
    ap.add_argument("command", choices=("check", "run", "learn", "who", "replay", "record-room"))
    ap.add_argument("args", nargs="*", metavar="NAME or FILE")
    ap.add_argument("--role", choices=("adult", "teen", "child"), help="for learn: what this person is")
    ap.add_argument("--requests", type=Path, help="for replay: the core's request-log directory, to compare with what was asked then")
    ap.add_argument("--minutes", type=float, help="for record-room: how long to record (at most 10)")
    ap.add_argument("--out", type=Path, help="for record-room: directory where the WAV file is written")
    a = ap.parse_intermixed_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("aioesphomeapi").setLevel(logging.WARNING)  # its debug log holds the audio
    try:
        cfg = load_config(a.config)
        if a.command == "check":
            return asyncio.run(check(cfg))
        if a.command == "replay":
            if len(a.args) != 1:
                raise ConfigError("usage: esphome-satellite replay CALL_DIR [--requests DIR]")
            return min(1, asyncio.run(replay(cfg, load_runs(Path(a.args[0])), before=load_requests(a.requests) if a.requests else None)))
        if a.command == "record-room":
            if a.args or a.minutes is None or a.out is None:
                raise ConfigError("usage: esphome-satellite record-room --minutes N --out DIR")
            key = secret(cfg.key_env)
            if cfg.key_env is not None and key is None:
                raise ConfigError(f"set {cfg.key_env} in the environment (the device's encryption key)")
            asyncio.run(record_room(cfg.host, cfg.port, key=key, minutes=a.minutes, out_dir=a.out))
            return 0
        if a.command in ("learn", "who"):
            if cfg.people is None:
                raise ConfigError("this needs the [people] section")
            if a.command == "who":
                print("\n".join(who(cfg.people, [Path(f) for f in a.args])))
            elif len(a.args) < 2 or a.role is None:
                raise ConfigError("usage: esphome-satellite learn NAME --role adult|teen|child FILE...")
            else:
                print(learn_voice(cfg.people, a.args[0], a.role, [Path(f) for f in a.args[1:]]))
            return 0
        print(cfg.who_line())
        asyncio.run(run(cfg))
        return 0
    except ConfigError as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
