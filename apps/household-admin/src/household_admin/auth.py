"""Who may use the admin API: one owner with a password, and tokens the owner made for apps.

The first start has no password. Until one is set nothing can be read or changed, and setting it needs a one-time code that is
printed in the terminal. Wrong tries are slowed down. Only digests are kept.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from household_admin.engine import Caller
from household_admin.files import private_dir, write_atomic
from household_admin.store import Refused, not_found

SCRYPT = {"n": 2**15, "r": 8, "p": 1}
SESSION_S, IDLE_S = 12 * 3600, 2 * 3600
SETUP_CODE_TTL_S = 3600  # one-time pairing code expires after one hour
SHORTEST = 10
FREE_TRIES, WAIT_S = 5, 10.0
KNOWN_BROWSERS = 20
FREE_FOR_ALL, REFILL_S = 30, 3.0  # wrong tries of everybody together, and how often one more is allowed after that
TOKEN = "sayso_"
CODE_LETTERS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # nothing that looks like something else


def one_time_code() -> str:
    return "-".join("".join(secrets.choice(CODE_LETTERS) for _ in range(4)) for _ in range(4))


def plain_code(code: str) -> str:
    return "".join(c for c in code.upper() if c.isalnum())


@dataclass
class Session:
    caller: Caller
    csrf: str
    made: float
    used: float
    password: str = ""  # which password it was opened with: another one ends it
    secure: bool = False  # True when created over HTTPS; never accepted over plain HTTP


class Tries:
    """After a few wrong tries, an address gets one more every ten seconds. For all addresses together there is a second limit, because
    an address can be made up. A try counts as wrong until it turns out right, so many at once are no way around it. Whoever is signed in
    is never asked here."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock, self._wrong, self._lock = clock, dict[str, tuple[int, float]](), threading.Lock()
        self._left, self._at = float(FREE_FOR_ALL), clock()

    def begin(self, address: str, *, own: bool = False) -> None:
        """One more try. ``Refused`` when it is too soon. ``own``: ``address`` is no address but something that only a browser that was in
        here before can have, so what strangers do does not count against it."""
        with self._lock:
            now = self._clock()
            count, last = self._wrong.get(address, (0, 0.0))
            self._left = min(float(FREE_FOR_ALL), self._left + (now - self._at) / REFILL_S)
            self._at = now
            left = last + WAIT_S - now if count >= FREE_TRIES else 0.0
            if left > 0 or (self._left < 1 and not own):
                raise Refused(f"Too many wrong tries. Wait {int(max(left, REFILL_S)) + 1} seconds.", code="slow_down", status=429)
            if address not in self._wrong and len(self._wrong) >= 1000:
                self._wrong.pop(min(self._wrong, key=lambda a: self._wrong[a][1]))
            self._wrong[address] = (count + 1, now)
            self._left -= not own

    def right(self, address: str, *, own: bool = False) -> None:
        with self._lock:
            self._wrong.pop(address, None)
            if not own:
                self._left = min(float(FREE_FOR_ALL), self._left + 1)


class Auth:
    def __init__(self, folder: Path, *, clock: Callable[[], float] = time.time, device_digests: Callable[[], Iterable[str]] = tuple) -> None:
        self._path = private_dir(folder) / "access.json"
        self._clock, self._device_digests = clock, device_digests
        self._lock = threading.RLock()
        self._hashing = threading.Lock()  # one at a time: each takes 32 MB
        self._sessions: dict[str, Session] = {}
        self.tries, self.token_tries, self.code_tries = Tries(clock), Tries(clock), Tries(clock)  # an app that guesses must not lock the owner out
        self._stamp: tuple[int, int, int] | None = None
        self._last: dict[str, Any] = {"tokens": []}
        self._setup_wrong = 0
        self._code_path = private_dir(folder) / "setup-code"
        self._code_at_path = private_dir(folder) / "setup-code.at"
        if self.is_set_up:
            self.setup_code = ""
            self._clear_code()
        else:
            self._ensure_code()

    @property
    def _data(self) -> dict[str, Any]:
        """What the file says now. Another program on this folder may have taken an access away or reset the password a moment ago, so
        it is looked at each time, and read again when it changed."""
        with self._lock:
            try:
                st = self._path.stat()
            except FileNotFoundError:
                self._stamp, self._last = None, {"tokens": []}
                return self._last
            stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
            if stamp != self._stamp:
                try:
                    data = json.loads(self._path.read_text(encoding="utf-8"))
                    base64.b64decode(data["password"]["hash"])
                    base64.b64decode(data["password"]["salt"])
                    if not isinstance(data["tokens"], list):
                        raise TypeError
                except (ValueError, KeyError, TypeError) as exc:  # never "no password yet": that would let the next visitor set one
                    raise Refused(f"{self._path} is damaged. Repair it, or start with --reset-password.", code="damaged_access", status=503) from exc
                self._stamp, self._last = stamp, data
            return self._last

    def _clear_code(self) -> None:
        self._code_path.unlink(missing_ok=True)
        self._code_at_path.unlink(missing_ok=True)

    @staticmethod
    def _read_code_and_age(folder: Path, now: float) -> tuple[str, bool]:
        """Return ``(code, expired)`` from ``setup-code`` and ``setup-code.at``."""
        code_path = folder / "setup-code"
        at_path = folder / "setup-code.at"
        try:
            code = code_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return "", False
        if not code:
            return "", False
        try:
            made = float(at_path.read_text(encoding="utf-8").strip())
        except (FileNotFoundError, ValueError):
            made = code_path.stat().st_mtime
        return code, (now - made) >= SETUP_CODE_TTL_S

    def _write_code(self, code: str, now: float) -> None:
        write_atomic(self._code_path, code + "\n", mode=0o600)
        write_atomic(self._code_at_path, f"{now}\n", mode=0o600)
        self.setup_code = code

    def _ensure_code(self) -> str:
        """Keep a valid existing code on disk so a second program (e.g. mcp) never overwrites it."""
        with self._lock, (self._path.parent / "access.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            now = self._clock()
            code, expired = self._read_code_and_age(self._path.parent, now)
            if code and not expired:
                self.setup_code = code
                return code
            fresh = one_time_code()
            self._write_code(fresh, now)
            return fresh

    @staticmethod
    def reset(folder: Path) -> None:
        (folder / "access.json").unlink(missing_ok=True)
        (folder / "setup-code").unlink(missing_ok=True)
        (folder / "setup-code.at").unlink(missing_ok=True)

    @staticmethod
    def has_password(folder: Path) -> bool:
        try:
            data = json.loads((folder / "access.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        except (ValueError, OSError) as exc:
            raise Refused(f"{folder / 'access.json'} is damaged. Repair it, or start with --reset-password.", code="damaged_access", status=503) from exc
        return isinstance(data, dict) and "password" in data

    @staticmethod
    def read_setup_code(folder: Path, *, clock: Callable[[], float] = time.time) -> str:
        code, expired = Auth._read_code_and_age(folder, clock())
        return "" if expired else code

    @staticmethod
    def is_setup_code_expired(folder: Path, *, clock: Callable[[], float] = time.time) -> bool:
        code, expired = Auth._read_code_and_age(folder, clock())
        return bool(code and expired)

    @staticmethod
    def rotate_setup_code(folder: Path, *, clock: Callable[[], float] = time.time) -> str:
        """Explicitly create a new one-time code in the 0600 file (never printed by Auth)."""
        folder = private_dir(folder)
        with (folder / "access.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            code = one_time_code()
            now = clock()
            write_atomic(folder / "setup-code", code + "\n", mode=0o600)
            write_atomic(folder / "setup-code.at", f"{now}\n", mode=0o600)
            return code

    @property
    def is_set_up(self) -> bool:
        return "password" in self._data

    @contextmanager
    def _change(self) -> Iterator[dict[str, Any]]:
        """Change the file as it is now, one program at a time."""
        with self._lock, (self._path.parent / "access.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = json.loads(json.dumps(self._data))
            yield data
            write_atomic(self._path, json.dumps(data), mode=0o600)

    # ---------------------------------------------------------------- password

    def _hash(self, password: str, salt: bytes) -> bytes:
        with self._hashing:
            return hashlib.scrypt(password.encode(), salt=salt, maxmem=64 * 1024 * 1024, dklen=32, **SCRYPT)

    def _set(self, password: str, *, first: bool = False) -> None:
        if not SHORTEST <= len(password) <= 200:
            raise Refused(f"Choose a password of at least {SHORTEST} characters. A few words are fine.", code="weak_password", status=400)
        salt = secrets.token_bytes(16)
        made = {"salt": base64.b64encode(salt).decode(), "hash": base64.b64encode(self._hash(password, salt)).decode()}
        with self._change() as data:
            if first and "password" in data:
                raise Refused("There is a password already. Sign in with it.", code="set_up_already", status=409)
            data["password"] = made

    def _fits(self, password: str) -> bool:
        p = self._data["password"]
        return hmac.compare_digest(self._hash(password[:200], base64.b64decode(p["salt"])), base64.b64decode(p["hash"]))

    def set_up(self, code: str, password: str, address: str, *, secure: bool = False) -> tuple[str, Session]:
        with self._lock:
            if self.is_set_up:
                raise Refused("There is a password already. Sign in with it.", code="set_up_already", status=409)
            now = self._clock()
            disk_code, expired = self._read_code_and_age(self._path.parent, now)
            if disk_code:
                self.setup_code = disk_code
            elif not self.setup_code:  # the password was reset by another program while this one runs
                self._new_code()
                expired = False
            if expired:
                raise Refused("This one-time code has expired. Run the code command with --new to make a new one.", code="code_expired", status=403)
            # Check the code before throttling so strangers exhausting wrong guesses can never block the owner.
            if not hmac.compare_digest(plain_code(code).encode(), plain_code(self.setup_code).encode()):
                self.code_tries.begin(address)
                self._setup_wrong += 1
                raise Refused("That is not the code. Open the one-time code on the computer it runs on.", code="wrong_code", status=403)
            self._set(password, first=True)
            self.setup_code = ""
            self._clear_code()
            return self._begin(secure=secure)

    def _new_code(self) -> None:
        self._setup_wrong = 0
        self._write_code(one_time_code(), self._clock())

    def knows(self, mark: str) -> bool:
        """Whether a browser was signed in here before. That opens nothing: it only gives it tries of its own."""
        digest = hashlib.sha256(mark.encode()).hexdigest()
        known = self._data.get("browsers", [])
        return bool(mark) and isinstance(known, list) and any(isinstance(k, str) and hmac.compare_digest(digest, k) for k in known)

    def remember(self) -> str:
        """A mark for a browser that just signed in."""
        mark = secrets.token_urlsafe(24)
        with self._change() as data:
            known = data.get("browsers", [])
            data["browsers"] = [*(known if isinstance(known, list) else []), hashlib.sha256(mark.encode()).hexdigest()][-KNOWN_BROWSERS:]
        return mark

    def sign_in(self, password: str, address: str, mark: str = "", *, secure: bool = False) -> tuple[str, Session]:
        if not self.is_set_up:
            raise Refused("Set a password first.", code="set_up_first", status=403)
        own = self.knows(mark)
        who = f"browser:{hashlib.sha256(mark.encode()).hexdigest()}" if own else address
        self.tries.begin(who, own=own)
        if not self._fits(password):
            raise Refused("That password is not right.", code="wrong_password", status=403)
        self.tries.right(who, own=own)
        with self._lock:
            return self._begin(secure=secure)

    def change_password(self, old: str, new: str, caller: Caller) -> None:
        self.tries.begin(f"change:{caller.id}", own=True)
        if not self._fits(old):
            raise Refused("The old password is not right.", code="wrong_password", status=403)
        self.tries.right(f"change:{caller.id}", own=True)
        with self._lock:
            self._set(new)
            for s in self._sessions.values():
                if s.caller.id == caller.id:
                    s.password = self._which()
            self._sessions = {k: s for k, s in self._sessions.items() if s.caller.id == caller.id}  # everybody else signs in again

    # ---------------------------------------------------------------- sessions of the page

    def _which(self) -> str:
        """Tells one password from another, without saying anything about it."""
        return hashlib.sha256(str(self._data.get("password", {}).get("hash", "")).encode()).hexdigest()

    def _begin(self, *, secure: bool = False) -> tuple[str, Session]:
        now = self._clock()
        self._sessions = {k: s for k, s in self._sessions.items() if self._alive(s, now)}
        key = secrets.token_urlsafe(32)
        session = Session(Caller("page:" + secrets.token_hex(6), "you, on the page", owner=True), secrets.token_urlsafe(24), now, now, self._which(), secure=secure)
        self._sessions[hashlib.sha256(key.encode()).hexdigest()] = session
        return key, session

    @staticmethod
    def _alive(s: Session, now: float) -> bool:
        return now - s.made < SESSION_S and now - s.used < IDLE_S

    def session(self, key: str, *, touch: bool = True, secure: bool) -> Session | None:
        s = self._sessions.get(hashlib.sha256(key.encode()).hexdigest()) if key else None
        if s is None or not self._alive(s, self._clock()) or not self.is_set_up or s.password != self._which():
            return None
        if s.secure and not secure:
            return None
        if touch:
            s.used = self._clock()
        return s

    def sign_out(self, key: str) -> None:
        self._sessions.pop(hashlib.sha256(key.encode()).hexdigest(), None)

    # ---------------------------------------------------------------- tokens of apps

    def tokens(self) -> list[dict[str, Any]]:
        return [{k: t[k] for k in ("id", "name", "made", "words", "groups")} for t in self._data["tokens"]]

    def make_token(self, name: str, *, words: bool, groups: list[str]) -> tuple[str, dict[str, Any]]:
        token = TOKEN + secrets.token_urlsafe(32)
        entry = {"id": secrets.token_hex(4), "name": name, "made": self._clock(), "words": words, "groups": sorted(set(groups)),
                 "digest": hashlib.sha256(token.encode()).hexdigest()}
        with self._change() as data:
            if len(data["tokens"]) >= 50:
                raise Refused("There are 50 already. Take one away first.")
            data["tokens"].append(entry)
        return token, {k: v for k, v in entry.items() if k != "digest"}

    def revoke_token(self, token_id: str) -> str:
        with self._change() as data:
            found = next((t for t in data["tokens"] if t["id"] == token_id), None)
            if found is None:
                raise not_found("such access")
            data["tokens"].remove(found)
            return found["name"]

    def bearer(self, token: str, address: str) -> Caller:
        """The caller behind a token, looked up in the file each time. The key of a satellite is refused by name: it proves a
        microphone, not an owner. Only an unknown token counts as a wrong try, so a good one is never held up."""
        digest = hashlib.sha256(token.encode()).hexdigest()
        found = None
        for t in self._data["tokens"]:
            if hmac.compare_digest(digest, t["digest"]):
                found = t
        if found is not None and self.is_set_up:
            return Caller(f"token:{found['id']}", found["name"], words=bool(found["words"]), groups=frozenset(found["groups"]))
        self.token_tries.begin(address)
        if any(hmac.compare_digest(digest, d) for d in self._device_digests()):
            raise Refused("This is the key of a satellite. It never opens the admin side.", code="device_key", status=403)
        raise Refused("This token is not known here.", code="unknown_token", status=401)
