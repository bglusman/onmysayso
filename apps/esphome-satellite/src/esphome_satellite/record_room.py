"""Record background room noise from a Voice PE to a local 16 kHz mono WAV.

Connects straight to the device, turns its ``Room recording`` switch on, writes incoming
microphone PCM to an owner-only WAV file, and turns the switch off on every exit path.
Never talks to speech-to-text, the core, or text-to-speech, and plays nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import math
import os
import signal
import time
import wave
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from aioesphomeapi import LogLevel, SwitchInfo, SwitchState, VoiceAssistantEventType as Ev
from aioesphomeapi.client import APIClient
from aioesphomeapi.core import APIConnectionError

from esphome_satellite.device import CONNECT_S, MUTES, ROOM_RECORDING, ipv4_address
from onmysayso_client.settings import ConfigError
from onmysayso_voice.transport import SAMPLE_RATE

log = logging.getLogger("esphome_satellite.record_room")

MAX_MINUTES = 10.0
START_AUDIO_S = 5.0
ROOM_RECORDING_OBJECT_ID = ROOM_RECORDING
BUSY_MSG = "another client (esphome-satellite run or Home Assistant?) holds this device's voice channel: stop it first"
MISSING_SWITCH_MSG = "this device's firmware has no 'Room recording' switch: flash deploy/voice-pe-firmware/firmware.yaml first"
MUTED_MSG = "the device is muted: unmute it before recording"
NO_AUDIO_MSG = "no audio arrived from the device"
_MUTE_WAIT_S = 0.2
SHORT_BY_S = 5.0  # a recording missing more than this, unless the person ended it, is an error


class _StrictWriter:
    """Rejects short writes so ``wave.Wave_write`` cannot silently lose audio."""

    def __init__(self, fh: io.BufferedWriter) -> None:
        self._fh = fh

    def write(self, data: bytes | bytearray | memoryview) -> int:
        n = self._fh.write(data)
        if n is None or n != len(data):
            raise OSError(f"short write: wrote {n} of {len(data)} bytes")
        return n

    def tell(self) -> int:
        return self._fh.tell()

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._fh.seek(offset, whence)

    def flush(self) -> None:
        self._fh.flush()


def validate_minutes(minutes: float) -> float:
    if not math.isfinite(minutes) or minutes <= 0 or minutes > MAX_MINUTES:
        raise ConfigError(f"--minutes must be greater than 0 and at most {MAX_MINUTES:g}")
    return minutes


def _open_owner_wav(out_dir: Path, *, now: Callable[[], datetime]) -> tuple[Path, io.BufferedWriter, wave.Wave_write]:
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = now().strftime("room-%Y%m%d-%H%M%S")
    for n in range(1000):
        name = f"{stamp}.wav" if n == 0 else f"{stamp}-{n}.wav"
        path = out_dir / name
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        fh = os.fdopen(fd, "wb")
        try:
            wav = wave.open(_StrictWriter(fh), "wb")  # type: ignore[arg-type]
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
        except Exception:
            fh.close()
            path.unlink(missing_ok=True)
            raise
        return path, fh, wav
    raise ConfigError(f"could not pick an unused WAV file name in {out_dir}")


async def record_room(
    host: str,
    port: int = 6053,
    *,
    key: str | None = None,
    minutes: float,
    out_dir: Path,
    make_client: Callable[..., Any] = APIClient,
    resolve_host: Callable[[str, int], Awaitable[str]] = ipv4_address,
    connect_timeout: float = CONNECT_S,
    start_timeout: float = START_AUDIO_S,
    now: Callable[[], datetime] = datetime.now,
    say: Callable[[str], None] = print,
) -> Path:
    duration_s = validate_minutes(minutes) * 60.0
    try:
        address = await resolve_host(host, port)
    except OSError as e:
        raise ConfigError(f"cannot find the device named {host} on the network ({type(e).__name__})") from e

    client = make_client(address, port, None, noise_psk=key, client_info="onmysayso-record-room")
    gone = asyncio.Event()
    busy = asyncio.Event()
    stop = asyncio.Event()
    got_audio = asyncio.Event()
    mute_ready = asyncio.Event()
    rec_key: int | None = None
    mute_key: int | None = None
    muted = False
    saw_rec_on = False
    turned_on = False
    recording = False
    started_run = False
    stop_reason: str | None = None
    by_person = False
    write_error: BaseException | None = None
    carry = b""
    frames_bytes = 0
    wav_path: Path | None = None
    wav_file: io.BufferedWriter | None = None
    wav: wave.Wave_write | None = None
    reached_end = False

    async def on_disconnect(_expected: bool) -> None:
        nonlocal stop_reason
        gone.set()
        if turned_on:
            stop_reason = stop_reason or "the device disconnected"
        stop.set()

    def on_log(entry: Any) -> None:
        nonlocal stop_reason
        if b"Multiple API Clients" in entry.message:
            if started_run or frames_bytes > 0:
                log.warning("another client tried to connect while recording; continuing")
                return
            busy.set()
            stop_reason = BUSY_MSG
            stop.set()

    def on_state(s: Any) -> None:
        nonlocal muted, saw_rec_on, stop_reason
        if not isinstance(s, SwitchState):
            return
        if mute_key is not None and s.key == mute_key:
            muted = bool(s.state)
            mute_ready.set()
            if muted and turned_on:
                stop_reason = "the device was muted; recording stopped"
                stop.set()
        elif rec_key is not None and s.key == rec_key:
            if s.state:
                saw_rec_on = True
            elif saw_rec_on and turned_on:
                stop_reason = "recording was turned off on the device"
                stop.set()

    async def on_start(_conversation: str, _flags: int, _settings: Any, _wake_word: str | None) -> int | None:
        nonlocal started_run
        if not recording or stop.is_set():
            return None
        started_run = True
        with contextlib.suppress(APIConnectionError, OSError):
            client.send_voice_assistant_event(Ev.VOICE_ASSISTANT_RUN_START, None)
            client.send_voice_assistant_event(Ev.VOICE_ASSISTANT_STT_START, None)
        return 0

    async def on_audio(data: bytes, _second_channel: bytes | None = None) -> None:
        nonlocal carry, frames_bytes, recording, stop_reason, write_error
        if not recording or wav is None or not data:
            return
        buf = carry + data
        n = len(buf) // 2 * 2
        carry = buf[n:]
        if n:
            try:
                wav.writeframesraw(buf[:n])
            except (OSError, wave.Error) as e:
                if write_error is None:
                    write_error = e
                    stop_reason = f"write failed ({type(e).__name__}: {e})"
                recording = False
                stop.set()
                return
            frames_bytes += n
            got_audio.set()

    async def on_stop(_abort: bool) -> None:
        nonlocal stop_reason
        if turned_on:
            stop_reason = stop_reason or "the device stopped streaming"
            stop.set()

    def on_signal() -> None:
        nonlocal by_person
        by_person = not stop.is_set()  # Ctrl-C after the device already ended it changes nothing
        stop.set()

    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, on_signal)
            installed.append(sig)

    try:
        try:
            async with asyncio.timeout(connect_timeout):
                await client.connect(on_stop=on_disconnect, login=True)
                entities, _ = await client.list_entities_services()
                rec_key = next((e.key for e in entities if isinstance(e, SwitchInfo) and e.object_id == ROOM_RECORDING_OBJECT_ID), None)
                if rec_key is None:
                    raise ConfigError(MISSING_SWITCH_MSG)
                mute_key = next((e.key for e in entities if isinstance(e, SwitchInfo) and e.object_id in MUTES), None)
                client.subscribe_logs(on_log, log_level=LogLevel.LOG_LEVEL_ERROR)
                client.subscribe_states(on_state)
                client.subscribe_voice_assistant(handle_start=on_start, handle_stop=on_stop, handle_audio=on_audio)
                known = await client.get_voice_assistant_configuration(connect_timeout)
                if mute_key is not None and not mute_ready.is_set():
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(mute_ready.wait(), _MUTE_WAIT_S)
        except (APIConnectionError, OSError, TimeoutError) as e:
            raise ConfigError(f"cannot reach the device at {host}: {type(e).__name__}") from e

        if busy.is_set() or not known.available_wake_words:
            raise ConfigError(BUSY_MSG)
        if muted:
            raise ConfigError(MUTED_MSG)

        wav_path, wav_file, wav = _open_owner_wav(out_dir, now=now)
        recording = True
        turned_on = True
        began = time.monotonic()
        client.switch_command(rec_key, True)
        wait_stop = asyncio.create_task(stop.wait())
        wait_audio = asyncio.create_task(got_audio.wait())
        try:
            _, pending = await asyncio.wait({wait_stop, wait_audio}, timeout=min(duration_s, start_timeout), return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        except BaseException:
            for task in (wait_stop, wait_audio):
                task.cancel()
            await asyncio.gather(wait_stop, wait_audio, return_exceptions=True)
            raise
        if got_audio.is_set() and not stop.is_set():
            remaining = duration_s - (time.monotonic() - began)
            if remaining > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), remaining)
        reached_end = True
    finally:
        recording = False
        for sig in installed:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.remove_signal_handler(sig)
        if turned_on and rec_key is not None:
            if started_run:
                with contextlib.suppress(APIConnectionError, OSError):
                    client.send_voice_assistant_event(Ev.VOICE_ASSISTANT_RUN_END, None)
            try:
                client.switch_command(rec_key, False)
            except (APIConnectionError, OSError, RuntimeError) as e:
                log.warning("could not turn off Room recording switch: %s", type(e).__name__)
        if wav is not None:
            try:
                wav.close()
            except (OSError, wave.Error) as e:
                if write_error is None:
                    write_error = e
        if wav_file is not None:
            try:
                wav_file.flush()
            except OSError as e:
                if write_error is None:
                    write_error = e
            try:
                wav_file.close()
            except OSError as e:
                if write_error is None:
                    write_error = e
        if wav_path is not None and frames_bytes == 0 and write_error is None:
            wav_path.unlink(missing_ok=True)
        completed = reached_end and write_error is None and not busy.is_set() and frames_bytes > 0 and wav_path is not None and wav_path.exists()
        with contextlib.suppress(APIConnectionError, OSError, TimeoutError):
            await client.disconnect(force=gone.is_set())
        if not completed and wav_path is not None and wav_path.exists():
            secs = frames_bytes / 2 / SAMPLE_RATE
            if write_error is not None:
                say(f"incomplete file left at {wav_path} ({secs:.1f} s)")
            else:
                say(f"recording interrupted; saved {secs:.1f} s to {wav_path}")

    if write_error is not None:
        where = f": {wav_path}" if wav_path is not None and wav_path.exists() else ""
        raise ConfigError(f"write failed ({type(write_error).__name__}: {write_error}); file is incomplete{where}")
    if busy.is_set():
        raise ConfigError(BUSY_MSG)
    if frames_bytes == 0:
        raise ConfigError(f"{NO_AUDIO_MSG} ({stop_reason})" if stop_reason else NO_AUDIO_MSG)
    if stop_reason:
        say(stop_reason)
    assert wav_path is not None
    secs = frames_bytes / 2 / SAMPLE_RATE
    say(f"saved {secs:.1f} s to {wav_path}")
    if not by_person and duration_s - secs > SHORT_BY_S:
        raise ConfigError(f"the recording is too short: asked for {duration_s:.0f} s, recorded {secs:.1f} s, "
                          f"{duration_s - secs:.1f} s missing ({stop_reason or 'audio stopped arriving'})")
    return wav_path
