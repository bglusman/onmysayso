"""The start-up rule for the opt-in raw recorder, shared by every app that can record (``librarian_voice.transport.raw_audio``)."""

from __future__ import annotations

import logging
import os
from collections.abc import Collection, Mapping

from librarian_client.settings import ConfigError
from librarian_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, RecordingStatus, recording_status


def check_recording_env(environ: Mapping[str, str] | None, *, log: logging.Logger, cannot_record: str | None = None,
                        require: bool = False) -> RecordingStatus:
    """Log (and return) whether recording is on. A directory without an account is a misconfiguration the process refuses to
    start with; ``require`` also refuses when recording is simply off. ``cannot_record`` says why the setup about to run could
    not write audio whatever the environment holds: then the status is OFF, because ON must mean audio is written."""
    env = os.environ if environ is None else environ
    status = recording_status(env.get(DIR_ENV), env.get(ACCOUNT_ENV))
    if status.enabled and cannot_record is not None:
        status = RecordingStatus(False, f"call recording OFF: {cannot_record}")
    log.log(logging.ERROR if status.error else logging.INFO, "%s", status.line)
    if status.error is not None:
        raise ConfigError(status.error)
    if require and not status.enabled:
        raise ConfigError(f"recording is required but {status.line}")
    return status


def records_everyone(environ: Mapping[str, str] | None, accounts: Collection[str] = ()) -> bool:
    """Whether nothing said on this device is left out. ``accounts``: all who can speak on it, where that is known."""
    env = os.environ if environ is None else environ
    account = env.get(ACCOUNT_ENV, "").strip()
    return recording_status(env.get(DIR_ENV), account).enabled and (account == EVERYONE or set(accounts) == {account})
