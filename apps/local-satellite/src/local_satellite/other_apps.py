"""Is another app using a microphone on this Mac (a call, a recording)? Then this satellite closes its own and stops talking.

macOS lets apps share a microphone, so this is not needed for the call to work: it keeps a call from waking the assistant, and the
assistant from talking into the call. CoreAudio says which processes are capturing (macOS 14.2 or later). Their names are used to leave
out the ones that are no call, and to tell the owner on this screen what it is waiting for; what they hear is never asked.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Collection
from pathlib import PurePosixPath

_FRAMEWORK = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"
_SYSTEM = 1  # kAudioObjectSystemObject
_PATH_MAX = 4096  # PROC_PIDPATHINFO_MAXSIZE
UNKNOWN = "an app macOS does not name"
# Parts of macOS that listen all the time or for themselves. A site adds its own with ``[listening] ignore_apps``.
SYSTEM_LISTENERS = frozenset({"historicalaudiod"})


class CannotTell(RuntimeError):
    """This system does not say which apps use the microphone."""


class _Address(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


def _code(four: str) -> int:
    return int.from_bytes(four.encode("ascii"), "big")


def _read(lib: ctypes.CDLL, obj: int, selector: str) -> list[int]:
    address, size = _Address(_code(selector), _code("glob"), 0), ctypes.c_uint32(0)
    if status := lib.AudioObjectGetPropertyDataSize(ctypes.c_uint32(obj), ctypes.byref(address), 0, None, ctypes.byref(size)):
        raise CannotTell(f"CoreAudio status {status}")
    values = (ctypes.c_uint32 * (size.value // 4))()
    if status := lib.AudioObjectGetPropertyData(ctypes.c_uint32(obj), ctypes.byref(address), 0, None, ctypes.byref(size), values):
        raise CannotTell(f"CoreAudio status {status}")
    return list(values)[: size.value // 4]


def names_of(path: str) -> tuple[str, ...]:
    """The names a program goes by, the best one to show first: its app ("Microsoft Teams") and its own file name."""
    if not path:
        return ()
    apps = [part.removesuffix(".app") for part in PurePosixPath(path).parts if part.endswith(".app")]
    return (*apps[:1], PurePosixPath(path).name)


def first_not_ignored(paths: Collection[str], ignored: Collection[str]) -> str | None:
    """The name of the first program that counts as a call. One without a name counts: better quiet than talking into a call."""
    skip = {name.casefold() for name in ignored}
    for path in paths:
        names = names_of(path)
        if skip.isdisjoint(name.casefold() for name in names):
            return names[0] if names else UNKNOWN
    return None


def _path_of(pid: int) -> str:
    buffer = ctypes.create_string_buffer(_PATH_MAX)
    length = ctypes.CDLL(None).proc_pidpath(ctypes.c_int(pid), buffer, ctypes.c_uint32(_PATH_MAX))
    return buffer.value.decode(errors="replace") if length > 0 else ""


def microphone_user(ignored: Collection[str] = ()) -> str | None:
    """The name of an app other than this one that is capturing sound, or None. ``SYSTEM_LISTENERS`` and ``ignored`` do not
    count. Raises ``CannotTell`` where the system does not say."""
    if sys.platform != "darwin":
        raise CannotTell("only macOS says")
    try:
        lib = ctypes.CDLL(_FRAMEWORK)
    except OSError as e:
        raise CannotTell("CoreAudio is missing") from e
    capturing = []
    for process in _read(lib, _SYSTEM, "prs#"):
        try:
            if _read(lib, process, "piri")[:1] == [1] and (pid := _read(lib, process, "ppid")[0]) != os.getpid():
                capturing.append(_path_of(pid))
        except CannotTell:
            continue  # it ended between the two questions
    return first_not_ignored(capturing, SYSTEM_LISTENERS.union(ignored))
