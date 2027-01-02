"""``local-satellite``: Librarian on this computer's microphone and speaker.

    local-satellite devices          list the audio devices by name (opens none of them)
    local-satellite check            check config, models, devices, the core and the speech servers (no microphone, no sound)
    local-satellite run              talk to it (space: talk, m: mute, s: stop talking, q: quit)
    local-satellite learn NAME --role adult|teen|child FILE...   learn a voice from recordings, for [people]
    local-satellite who FILE...                                  how much a recording is like each voice
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import signal
import sys
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from onmysayso_protocol.messages import room_name_problem
from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.people import check_people, learn_voice, who
from onmysayso_client.recording import last_sound_words
from onmysayso_voice.speakerid.embedders import front_end
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, find_collisions
from onmysayso_client.settings import ConfigError, secret
from onmysayso_client.wyoming_client import WyomingError, WyomingSynthesizer, WyomingTranscriber
from onmysayso_voice.transport import SAMPLE_RATE
from onmysayso_voice.transport.raw_audio import DIR_ENV, expire_at_startup, recording_dirs, recording_env
from onmysayso_voice.turn_config import TurnDetectorError, build_turn_detector_factory
from onmysayso_voice.voxturn import VOXTURN_LICENSE
from local_satellite.audio_io import DeviceNotFound, Resampler, SoundDeviceBackend, find_device
from local_satellite.config import Config, load_config
from local_satellite.other_apps import microphone_user
from local_satellite.session import CORE_PROBLEMS, Session, build_spotter, recording_check, silero_model

log = logging.getLogger("local_satellite")
REPEAT_S = 0.6  # a talk key held down repeats: presses closer together than this are one


class StateLine:
    """One line that is rewritten on a terminal, or one log line per change without one (a service)."""

    def __init__(self) -> None:
        self._tty = sys.stdout.isatty()
        self._last = ""

    def show(self, line: str) -> None:
        if line == self._last:
            return
        self._last = line
        print(f"\r\x1b[2K{line}" if self._tty else line, end="" if self._tty else "\n", flush=True)


@contextlib.contextmanager
def keys(on_key):
    """Single key presses from the terminal, without Enter. Does nothing when there is no terminal."""
    if not sys.stdin.isatty():
        yield
        return
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    loop = asyncio.get_running_loop()

    def pressed() -> None:
        data = os.read(fd, 1)
        if data:
            on_key(data.decode("ascii", "ignore").lower())
        else:  # the terminal is gone: always "readable" from now on
            loop.remove_reader(fd)

    try:
        tty.setcbreak(fd)
        loop.add_reader(fd, pressed)
        yield
    finally:
        loop.remove_reader(fd)
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def key_handler(session: Session, go: Callable[[Coroutine[Any, Any, None]], None], talk_key: str,
                clock: Callable[[], float] = time.monotonic) -> Callable[[str], None]:
    """What one key press does. ``go`` runs a coroutine beside the voice loop."""
    talked = float("-inf")

    def key(k: str) -> None:
        nonlocal talked
        if k == talk_key:
            again, talked = clock() - talked < REPEAT_S, clock()
            if not again:
                go(session.press())
        elif k == "m":
            go(session.set_mute(not session.muted))
        elif k == "s":
            go(session.interrupt())
        elif k == "q":
            session.quit()
    return key


async def run(cfg: Config) -> None:
    line = StateLine()
    session = Session(cfg, SoundDeviceBackend(), on_change=lambda: line.show(session.state_line()),
                      mic_in_use=(lambda: microphone_user(cfg.ignore_apps)) if cfg.yield_to_calls else None)
    tasks: set[asyncio.Task[None]] = set()

    def go(coro) -> None:
        t = asyncio.create_task(coro)
        tasks.add(t)
        t.add_done_callback(tasks.discard)

    key = key_handler(session, go, cfg.talk_key)

    async def refresh() -> None:  # a conversation window closes by time, with no event
        while True:
            line.show(session.state_line())
            await asyncio.sleep(0.5)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, session.quit)
    loop.add_signal_handler(signal.SIGUSR1, lambda: key("m"))  # mute from another terminal: kill -USR1 <pid>
    go(refresh())
    with keys(key):
        try:
            await session.run()
        finally:
            for t in list(tasks):
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    print()


def _recording_words(cfg: Config) -> str:
    if not recording_check(cfg):
        return "recording is off"
    return f"recording is ON; {last_sound_words(recording_env(cfg.recording, os.environ)[DIR_ENV].strip())}"


async def check(cfg: Config) -> int:
    """Everything that can be checked without listening or making a sound."""
    bad = 0

    def report(ok: bool, what: str) -> None:
        nonlocal bad
        bad += not ok
        print(("ok       " if ok else "PROBLEM  ") + what)

    if problem := room_name_problem(cfg.room):
        print(f"note     [room] name of {cfg.core.device_id}: {problem}")
    try:
        devices, wanted = SoundDeviceBackend().devices(), ((cfg.input, False), (cfg.output, True))
    except DeviceNotFound as e:   # the rest can be checked without sound
        devices, wanted = [], ()
        report(False, str(e))
    for name, output in wanted:
        try:
            d = find_device(devices, name, output=output)
            report(True, f"{'output' if output else 'input'} device {d.name!r} at {d.rate} Hz")
        except DeviceNotFound as e:
            report(False, str(e))
    for what in (lambda: f"wake word: {cfg.wake}" if build_spotter(cfg) or cfg.wake != "acoustic" else "",
                 lambda: silero_model(cfg) and "voice activity model",
                 lambda: (f"turn detector: voxturn ({VOXTURN_LICENSE}) at {cfg.turn_detector.voxturn_model_dir} (directory checked; model not loaded)"
                          if build_turn_detector_factory(cfg.turn_detector) is not None else "turn detector: silence"),
                 lambda: _recording_words(cfg)):
        try:
            report(True, str(what()))
        except (ConfigError, TurnDetectorError) as e:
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
    token = secret(cfg.core.token_env)
    if token is None:
        report(False, f"set {cfg.core.token_env} in the environment (this device's own token)")
    else:
        brain = CoreBrain(cfg.core, token, room=cfg.room)
        # The core hands over an overdue timer once, to whoever connects: show it here, or nobody hears of it.
        brain.set_notify_sink(lambda account, kind, text, label, duration: print(f"note     the core just announced: {text}"))
        try:
            problem = await brain.ensure_connected(cfg.account)
            await asyncio.sleep(0.5 if problem is None else 0)
        finally:
            await brain.close()
        report(problem is None, "the core knows this device and its account" if problem is None else
               f"{CORE_PROBLEMS.get(problem, problem)} at {cfg.core.url} (is the tunnel up? is the device entry in the core's config?)")
    try:
        tts = WyomingSynthesizer(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)
        speech = b"".join([c async for c in tts.synthesize_pcm("Librarian is ready.")])
        report(bool(speech), "text to speech answers")
        heard = await WyomingTranscriber(cfg.stt.host, cfg.stt.port, language=cfg.stt_language).transcribe(
            Resampler(cfg.tts_sample_rate, SAMPLE_RATE).push(speech, last=True))
        report("ready" in heard.lower(), "speech to text understands the text-to-speech voice")
    except WyomingError as e:
        report(False, str(e))
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="local-satellite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="satellite TOML file (default: $LOCAL_SATELLITE_CONFIG or ~/.config/onmysayso/satellite.toml)")
    ap.add_argument("-v", "--verbose", action="store_true", help="log what happens (never what is said)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("devices", help="list audio devices by name")
    sub.add_parser("check", help="check the setup without listening or making a sound")
    sub.add_parser("run", help="start the satellite")
    learn_p = sub.add_parser("learn", help="learn a voice from recordings, for [people]")
    learn_p.add_argument("name", help="lowercase name of the person")
    learn_p.add_argument("--role", required=True, choices=("adult", "teen", "child"), help="what this person is")
    learn_p.add_argument("files", nargs="+", help="recording files")
    who_p = sub.add_parser("who", help="how much a recording is like each voice")
    who_p.add_argument("files", nargs="+", help="recording files")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        if a.command == "devices":
            for d in SoundDeviceBackend().devices():
                uses = " and ".join(w for w, n in (("input", d.inputs), ("output", d.outputs)) if n)
                print(f"{d.name!r}: {uses}, {d.rate} Hz" + (", default input" if d.default_input else "")
                      + (", default output" if d.default_output else ""))
            return 0
        cfg = load_config(a.config)
        if a.command == "check":
            return asyncio.run(check(cfg))
        if a.command in ("learn", "who"):
            if cfg.people is None:
                raise ConfigError("this needs the [people] section")
            if a.command == "who":
                print("\n".join(who(cfg.people, [Path(f) for f in a.files])))
            else:
                print(learn_voice(cfg.people, a.name, a.role, [Path(f) for f in a.files]))
            return 0
        for directory in recording_dirs(cfg.recording, os.environ):
            expire_at_startup(directory)
        print(cfg.who_line())
        if cfg.wake != "acoustic":
            print({"off": "WAKE WORD OFF: it answers everything it hears.",
                   "transcript": "TRANSCRIPT WAKE: everything said here is sent to the speech-to-text server."}[cfg.wake])
        if cfg.turn_detector.detector == "voxturn":
            print(f"TURN DETECTOR: voxturn ({VOXTURN_LICENSE}) from {cfg.turn_detector.voxturn_model_dir}")
        print(f"Keys: {'space' if cfg.talk_key == ' ' else cfg.talk_key} talk, m mute, s stop talking, q quit.")
        asyncio.run(run(cfg))
        return 0
    except (ConfigError, DeviceNotFound) as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
