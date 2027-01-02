"""Opt-in diagnostic capture of incoming microphone PCM before VAD or playback muting."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import stat as stat_module
import time
import uuid
import wave

from onmysayso_voice.transport.types import SAMPLE_RATE

log = logging.getLogger(__name__)

RECORDING_KEYS = frozenset({"enabled", "consent", "dir", "account"})
RETENTION_S = 7 * 86400
DIR_ENV, ACCOUNT_ENV = "ONMYSAYSO_RAW_AUDIO_DIR", "ONMYSAYSO_RAW_AUDIO_ACCOUNT"
DEBUG_ENV, DEBUG_DIR_ENV = "ONMYSAYSO_DEBUG_AUDIO", "ONMYSAYSO_DEBUG_AUDIO_DIR"
EVERYONE = "*"  # as the account: whoever speaks here, children and guests included. For a household that debugs together


@dataclass(frozen=True)
class RecordingStatus:
    """Whether whole-call recording will run. ``line`` is safe to log: the account only ever appears as a short hash.
    ``error`` is set when the settings contradict each other (a directory but no account records nothing)."""

    enabled: bool
    line: str
    error: str | None = None


def check_recording_dir(directory: str) -> str | None:
    """None when ``directory`` is missing (will be created with mode 0700) or is a private directory owned by this user;
    otherwise a plain-text reason why recording cannot use it."""
    p = Path(directory)
    try:
        info = p.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"cannot inspect raw audio directory {directory}: {exc}"
    if not stat_module.S_ISDIR(info.st_mode):
        return f"raw audio directory {directory} is not a directory"
    if info.st_uid != os.getuid():
        return f"raw audio directory {directory} is not owned by this user"
    if info.st_mode & 0o077:
        return f"raw audio directory {directory} has mode {stat_module.S_IMODE(info.st_mode):04o} (must be 0700)"
    if not os.access(p, os.W_OK | os.X_OK):
        return f"raw audio directory {directory} cannot be written to (mode {stat_module.S_IMODE(info.st_mode):04o}, must be 0700)"
    return None


def recording_status(directory: str | None, account: str | None) -> RecordingStatus:
    """What the two recording settings add up to. Both are needed: the directory alone silently records nothing."""
    d, a = (directory or "").strip(), (account or "").strip()
    if d and not a:
        err = f"{DIR_ENV} is set but {ACCOUNT_ENV} is not: no call will be recorded. Set {ACCOUNT_ENV} to the consenting adult's account, or to {EVERYONE} for everyone"
        return RecordingStatus(False, f"call recording OFF (misconfigured): {err}", err)
    if a and not d:
        return RecordingStatus(False, f"call recording OFF: {ACCOUNT_ENV} is set but {DIR_ENV} is not")
    if not d:
        return RecordingStatus(False, "call recording OFF (not configured)")
    if a == EVERYONE:
        return RecordingStatus(True, "call recording ON for EVERYONE who speaks here")
    tag = hashlib.sha256(a.encode("utf-8")).hexdigest()[:12]
    return RecordingStatus(True, f"call recording ON for 1 account (acct={tag})")
@dataclass(frozen=True)
class RecordingSettings:
    """The ``[recording]`` table of a satellite's file. ``consent``: the people who can be heard there have agreed. It is its own
    decision: what kind of room it is says nothing about it."""

    enabled: bool = False
    consent: bool = False
    dir: str = ""
    account: str = EVERYONE


def recording_settings(section: Mapping[str, Any], errors: list[str]) -> RecordingSettings:
    enabled, consent = section.get("enabled", False), section.get("consent", False)
    directory, account = section.get("dir", ""), section.get("account", EVERYONE)
    if not isinstance(enabled, bool) or not isinstance(consent, bool):
        errors.append("[recording] enabled and consent must be true or false")
        return RecordingSettings()
    if not isinstance(directory, str) or not isinstance(account, str) or not account.strip():
        errors.append("[recording] dir and account must be strings")
        return RecordingSettings()
    if enabled and not directory.strip():
        errors.append("[recording] dir is required when enabled is true")
    if enabled and not consent:
        errors.append("[recording] consent = true is required when enabled is true: set it once the people who can be heard there have agreed")
    directory = os.path.expanduser(directory.strip())  # "~name" nobody has stays as written
    if enabled and directory.startswith("~"):
        errors.append(f"[recording] dir {directory!r} names a home directory nobody has")
    return RecordingSettings(enabled, consent, directory, account.strip())


def recording_env(settings: RecordingSettings, environ: Mapping[str, str]) -> Mapping[str, str]:
    """``environ`` with the file's recording settings in it. What the environment already says wins, so one run can be changed.
    The installer's ``debug_audio = "everyone"`` arrives as DEBUG_ENV and DEBUG_DIR_ENV; consent still comes from the file."""
    if environ.get(DEBUG_ENV) == "everyone" and not environ.get(DIR_ENV) and not environ.get(ACCOUNT_ENV):
        return {**environ, DIR_ENV: environ.get(DEBUG_DIR_ENV) or settings.dir, ACCOUNT_ENV: EVERYONE}
    if not settings.enabled or environ.get(DIR_ENV) or environ.get(ACCOUNT_ENV):
        return environ
    return {**environ, DIR_ENV: settings.dir, ACCOUNT_ENV: settings.account}


def recording_dirs(settings: RecordingSettings, environ: Mapping[str, str]) -> list[str]:
    """Everywhere this setup may have recorded, whether or not it records now: what is there still expires."""
    return list(dict.fromkeys(d for d in (environ.get(DIR_ENV), settings.dir, environ.get(DEBUG_DIR_ENV)) if d))


def recording_banner(on: bool, environ: Mapping[str, str]) -> str:
    """One line that cannot be missed, at every start."""
    if on:
        return f"=== RAW AUDIO RECORDING: ON === saved in {environ.get(DIR_ENV, '')} for {RETENTION_S // 86400} days"
    return "=== RAW AUDIO RECORDING: OFF === to debug what was heard, set [recording] enabled = true and consent = true"


KEEP_MARKER = "keep"  # a file of this name in a call directory holds it until removed (e.g. training not finished)
# The names this module creates. Retention deletes nothing else, whatever the configured directory also holds.
_RECORDED = r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{32}"
_CALL_DIR = re.compile(_RECORDED)
_CALL_WAV = re.compile(_RECORDED + r"\.wav")


def prune_old_calls(root: Path) -> None:
    """Delete this user's call directories (not symlinks) under ``root`` older than the retention period.
    A missing ``root`` means nothing was ever recorded."""
    cutoff = time.time() - RETENTION_S
    if not root.is_dir():
        return
    for old in root.iterdir():
        if not _CALL_DIR.fullmatch(old.name):
            continue
        try:
            info = old.lstat()
            if (stat_module.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and info.st_mtime < cutoff
                    and not (old / KEEP_MARKER).exists()):
                shutil.rmtree(old)
        except FileNotFoundError:
            continue  # another call pruned it first
        except OSError as exc:
            log.warning("could not prune old call directory %s: %s", old.name, exc)


def expire_at_startup(directory: str | None) -> None:
    """Apply the retention period when the agent starts, whether or not recording is still on."""
    if not directory:
        return
    try:
        prune_old_calls(Path(directory))
    except OSError as exc:
        log.warning("could not prune old recordings: %s", exc)


WAV_HEADER = 44  # what ``wave`` writes before PCM samples
FORGET_LOOKS_BACK = 600 * 2 * SAMPLE_RATE  # bytes: how far back a request to be forgotten is looked for


SOUND_LOOKS_BACK = 600 * 2 * SAMPLE_RATE  # bytes: how much of the end of a track is looked through for sound


def _has_sound(track: Path) -> bool:
    """Whether the end of ``track`` holds anything but silence."""
    with track.open("rb") as read:
        end = read.seek(0, os.SEEK_END)
        first = max(WAV_HEADER, end - SOUND_LOOKS_BACK)
        while end > first:
            start = max(first, end - (1 << 20))
            read.seek(start)
            chunk = read.read(end - start)
            if chunk.count(0) != len(chunk):
                return True
            end = start
    return False


def last_sound(directory: str) -> tuple[str, float | None]:
    """What the files in a recording folder prove: ("saved", when a microphone's sound was last written), ("none", None),
    ("missing", None) when the folder is not there, or ("unknown", None) when it cannot be looked into. Replies do not count."""
    tracks: list[tuple[float, Path]] = []
    try:
        for call in Path(directory).iterdir():
            if not _CALL_DIR.fullmatch(call.name):
                continue
            try:
                with (call / "events.jsonl").open(encoding="utf-8") as events:
                    reply = json.loads(events.readline())["reply_file"]
                tracks += [(t.lstat().st_mtime, t) for t in call.iterdir() if _CALL_WAV.fullmatch(t.name) and t.name != reply]
            except (FileNotFoundError, ValueError, KeyError):
                continue  # pruned just now, or only just being made
        for written, track in sorted(tracks, reverse=True):
            if _has_sound(track):
                return "saved", written
    except FileNotFoundError:
        return "missing", None
    except OSError as exc:
        log.warning("could not look for recorded sound in %s: %s", directory, exc)
        return "unknown", None
    return "none", None


class RawAudioCapture:
    def __init__(self, directory: str, identity: str, sample_rate: int = SAMPLE_RATE) -> None:
        root = Path(directory)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        stat = root.lstat()
        if not stat_module.S_ISDIR(stat.st_mode) or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
            raise PermissionError("raw audio directory must be private and owned by this user")
        cutoff = time.time() - RETENTION_S
        for old in root.glob("*.wav"):
            if not _CALL_WAV.fullmatch(old.name):
                continue
            try:
                info = old.lstat()
                if stat_module.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_mtime < cutoff:
                    old.unlink()
            except FileNotFoundError:
                continue
        name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex + ".wav"
        self.path = root / name
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        # wave does not close a file object it was handed, so this class owns and closes it.
        self._file = os.fdopen(fd, "wb")
        try:
            self._stream = wave.open(self._file, "wb")
            self._stream.setnchannels(1)
            self._stream.setsampwidth(2)
            self._stream.setframerate(sample_rate)
        except BaseException:
            self._file.close()
            raise
        self._bytes = 0
        self._failed = False
        log.warning("raw audio capture started identity=%s path=%s", identity, self.path)

    @property
    def failed(self) -> bool:
        """Writing failed, or the file is no longer where it was made (deleted or moved): what is written then is lost."""
        if not self._failed and not self._file.closed:
            try:
                there = os.path.samestat(os.stat(self.path), os.fstat(self._file.fileno()))
            except OSError:
                there = False
            if not there:
                self._failed = True
                log.warning("raw audio file is gone, capture stopped path=%s", self.path)
        return self._failed

    def write(self, pcm: bytes) -> None:
        """Best effort: a full disk stops the capture and never the call."""
        if self.failed:
            return
        data = pcm[: len(pcm) - len(pcm) % 2]
        try:
            self._stream.writeframesraw(data)
        except OSError as exc:
            self._failed = True
            log.warning("raw audio write failed, capture stopped path=%s: %s", self.path, exc)
            return
        self._bytes += len(data)

    def close(self) -> None:
        try:
            self._stream.close()
        except OSError as exc:
            log.warning("raw audio header not finalized path=%s: %s", self.path, exc)
        finally:
            self._file.close()
        log.warning("raw audio capture saved path=%s bytes=%d", self.path, self._bytes)

    @property
    def bytes_written(self) -> int:
        return self._bytes

    def erase(self, since: int) -> None:
        """Overwrite with silence what was written from byte ``since`` on. Also when the file is closed by now."""
        since = max(0, min(since - since % 2, self._bytes))
        if since == self._bytes:
            return
        try:
            if not self._file.closed:
                self._file.flush()
            fd = os.open(self.path, os.O_WRONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "wb") as out:
                out.seek(WAV_HEADER + since)
                out.write(bytes(self._bytes - since))
        except OSError as exc:
            log.warning("raw audio could not be erased path=%s: %s", self.path, exc)

    def forget(self, pcm: bytes) -> None:
        """Erase from where ``pcm`` was heard to the end. Not found: the last half minute more than it is long."""
        start = max(0, self._bytes - FORGET_LOOKS_BACK)
        at = -1
        try:
            if not self._file.closed:
                self._file.flush()
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as read:
                read.seek(WAV_HEADER + start)
                at = read.read().rfind(pcm) if pcm else -1
        except OSError as exc:
            log.warning("raw audio could not be searched path=%s: %s", self.path, exc)
        self.erase(start + at if at >= 0 else self._bytes - len(pcm) - 30 * 2 * SAMPLE_RATE)


class CallAudioLog:
    """Private per-call directory containing all microphone tracks, replies, and timing events."""

    def __init__(self, parent: str, reply_rate: int) -> None:
        self.opened = time.monotonic()
        root = Path(parent)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
        if not stat_module.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("raw audio directory must be private and owned by this user")
        prune_old_calls(root)
        self.path = root / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex)
        self.path.mkdir(mode=0o700)
        fd = os.open(self.path / "events.jsonl", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        self._events = os.fdopen(fd, "w", encoding="utf-8")
        try:
            self.reply = RawAudioCapture(str(self.path), "assistant", reply_rate)
        except BaseException:
            self._events.close()
            raise
        self.event("call_start", reply_file=self.reply.path.name, reply_rate=reply_rate)

    def event(self, kind: str, **details: object) -> None:
        """Best effort, like the audio: a failed log write is reported and never reaches the call."""
        try:
            self._events.write(json.dumps({"time_ns": time.time_ns(), "event": kind, **details}) + "\n")
            self._events.flush()
        except OSError as exc:
            log.warning("call event log write failed (%s): %s", kind, exc)

    def close(self) -> None:
        self.event("call_end")
        try:
            self.reply.close()
        finally:
            self._events.close()
