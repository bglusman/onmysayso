"""Adding a satellite with a one-time code.

The owner says on the page what the new device is and what it may do. That gives a code, shown as text and as a QR code, which
works once and for a quarter of an hour. Whoever brings the code gets the device's own key and its settings file; at that moment,
and not before, the household learns of the device, and keeps only the digest of the key. The owner's page never shows the key.

Five wrong codes end all codes that are waiting, so guessing is pointless, and nobody's address is locked out.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from household_admin.auth import one_time_code, plain_code
from household_admin.store import Refused

LASTS_S = 15 * 60
WRONG_IN_ALL = 5


@dataclass
class Pending:
    id: str
    digest: str  # of the code
    args: dict[str, Any]
    until: float


@dataclass
class Pairings:
    clock: Callable[[], float]
    _all: dict[str, Pending] = field(default_factory=dict)
    _wrong: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self, args: dict[str, Any]) -> tuple[Pending, str]:
        code = one_time_code()
        with self._lock:
            self._clean()
            if len(self._all) >= 10:
                raise Refused("Ten codes are waiting already. Use or cancel one first.")
            p = Pending(secrets.token_hex(4), _digest(code), args, self.clock() + LASTS_S)
            self._all[p.id] = p
            self._wrong = 0
        return p, code

    def _clean(self) -> None:
        self._all = {k: p for k, p in self._all.items() if p.until > self.clock()}

    def waiting(self) -> list[Pending]:
        with self._lock:
            self._clean()
            return list(self._all.values())

    def cancel(self, pending_id: str) -> bool:
        with self._lock:
            return self._all.pop(pending_id, None) is not None

    def take(self, code: str) -> Pending:
        """The pairing behind a code, which is used up by this."""
        digest = _digest(code)
        with self._lock:
            self._clean()
            found = None
            for p in self._all.values():
                if hmac.compare_digest(p.digest, digest):
                    found = p
            if found is None:
                self._wrong += 1
                if self._wrong >= WRONG_IN_ALL:
                    self._all.clear()
                    self._wrong = 0
                raise Refused("This code does not work, or no longer. Make a new one on the page.", code="wrong_code", status=403)
            return self._all.pop(found.id)


def _digest(code: str) -> str:
    return hashlib.sha256(plain_code(code).encode()).hexdigest()


def new_key() -> tuple[str, str]:
    """A device's key, and the digest that the household keeps of it."""
    key = secrets.token_urlsafe(32)
    return key, hashlib.sha256(key.encode()).hexdigest()


def settings_file(*, kind: str, device_id: str, room: str, private: bool, account: str, core_url: str, speech: dict[str, Any], host: str) -> str:
    """The settings of a new satellite, as its own program reads them."""
    from household_admin.files import _toml_value as v

    device = (f"host = {v(host)}" if kind == "voice" else 'input = "default"\noutput = "default"')
    listening = "" if kind == "voice" else '\n[listening]\nwake = "acoustic"\nphrases = ["okay say so", "on my say so"]\n'
    return f"""# Settings of one satellite, made by the admin page. Its key is not in here: put it in the variable named below.

[device]
{device}

[room]
name = {v(room)}
# "private": whoever speaks is treated as the account below. "shared": everybody is a guest.
kind = "{'private' if private else 'shared'}"
account = {v(account)}

[core]
url = {v(core_url)}
device_id = {v(device_id)}
token_env = "{TOKEN_ENV}"

[stt]
host = {v(speech['stt'][0])}
port = {speech['stt'][1]}

[tts]
host = {v(speech['tts'][0])}
port = {speech['tts'][1]}
{listening}"""


TOKEN_ENV = "ONMYSAYSO_SATELLITE_TOKEN"
