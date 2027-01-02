"""The start-up rule for the opt-in raw recorder, shared by every app that can record (``onmysayso_voice.transport.raw_audio``)."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Collection, Mapping
from pathlib import Path

from onmysayso_client.settings import ConfigError
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, RecordingStatus, check_recording_dir, last_sound, recording_status


def check_recording_env(environ: Mapping[str, str] | None, *, log: logging.Logger, cannot_record: str | None = None,
                        require: bool = False) -> RecordingStatus:
    """Log (and return) whether recording is on. A directory without an account, or one that cannot be written to privately,
    is a misconfiguration the process refuses to start with; ``require`` also refuses when recording is simply off. ``cannot_record`` says why the setup about to run could
    not write audio whatever the environment holds: then the status is OFF, because ON must mean audio is written."""
    env = os.environ if environ is None else environ
    status = recording_status(env.get(DIR_ENV), env.get(ACCOUNT_ENV))
    if status.enabled and cannot_record is not None:
        status = RecordingStatus(False, f"call recording OFF: {cannot_record}")
    if status.enabled and (err := check_recording_dir(env[DIR_ENV].strip())) is not None:
        status = RecordingStatus(False, f"call recording OFF (misconfigured): {err}", err)
    log.log(logging.ERROR if status.error else logging.INFO, "%s", status.line)
    if status.error is not None:
        raise ConfigError(status.error)
    if require and not status.enabled:
        raise ConfigError(f"recording is required but {status.line}")
    return status


def ready_recording_dir(directory: str) -> None:
    """Make the folder a recording goes to, before anything says that recording is on."""
    try:
        Path(directory).mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"call recording OFF (misconfigured): cannot create raw audio directory {directory}: {exc.strerror}") from exc


def check_recording_creatable(directory: str) -> None:
    """For ``check``, which makes nothing: refuse a missing folder that the start would not be able to make."""
    nearest = Path(directory).absolute()
    while not os.path.lexists(nearest):
        nearest = nearest.parent
    if nearest != Path(directory).absolute() and not (nearest.is_dir() and os.access(nearest, os.W_OK | os.X_OK)):
        raise ConfigError(f"call recording OFF (misconfigured): cannot create raw audio directory {directory}: "
                          f"{nearest} is not a folder this user can write to")


def last_sound_words(directory: str) -> str:
    """For ``check``: when sound was last written to ``directory``, as the files there show it."""
    state, written = last_sound(directory)
    if written is not None:
        return f"sound last written {time.strftime('%Y-%m-%d %H:%M', time.localtime(written))}"
    return {"none": "no sound written there yet", "missing": f"the folder {directory} is not there, so no sound is saved in it",
            "unknown": f"cannot look for sound in {directory}"}[state]


def records_everyone(environ: Mapping[str, str] | None, accounts: Collection[str] = ()) -> bool:
    """Whether nothing said on this device is left out. ``accounts``: all who can speak on it, where that is known."""
    env = os.environ if environ is None else environ
    account = env.get(ACCOUNT_ENV, "").strip()
    return recording_status(env.get(DIR_ENV), account).enabled and (account == EVERYONE or set(accounts) == {account})
