"""Saving a marked moment when somebody says "that was wrong" (and its variants).

Owns the exact-sentence matcher, the bounded in-memory ring of recent turns per device (so marks do not depend on
``debug.save_requests``), and the private file store under ``<state_dir>/marked-moments/<id>.json`` (folder 0700,
file 0600, atomic rename, no symlinks followed, capped count and bytes, 30-day expiry).
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import stat
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DIR_NAME = "marked-moments"
SCENES_DIR_NAME = "local-scenes"
SATELLITE_KINDS = ("room_speaker", "computer", "matrix_call", "matrix_chat")
INPUT_SOURCES = ("wake", "followup", "typed", "call")
WINDOW_S = 180.0
MAX_CONTEXT_TURNS = 3  # the marked turn plus up to two before it
MAX_RECENT_PER_DEVICE = 8
MAX_DEVICES = 128
KEEP_DAYS = 30
MAX_FILES = 200
MAX_TOTAL_BYTES = 2_000_000
DEFAULT_DAILY_LIMIT = 20
NOTED_REPLY = "Noted."
NOTHING_TO_SAVE_REPLY = "There is nothing I can save."

_ID_FILE_RE = re.compile(r"^([0-9a-f]{12})\.json$")
_SCENE_FILE_RE = re.compile(r"^([0-9a-f]{12})\.yaml$")

# Exact sentence openers that identify a mark phrase (no arbitrary prefix words allowed).
_PHRASE = (
    r"(?:"
    r"that\s+(?:was|is)\s+wrong"
    r"|that(?:'|’)?s\s+wrong"
    r"|that(?:\s+(?:is\s+not|isn(?:'|’)?t|was\s+not|wasn(?:'|’)?t)|(?:'|’)?s\s+not)\s+what\s+i\s+said"
    r"|you\s+(?:did\s+not|didn(?:'|’)?t)\s+hear\s+me\s+right"
    r")"
)
# After the mark phrase:
# - end of sentence (with optional . or !, never a question mark)
# - a punctuation separator (comma, period, semicolon, colon, dash) followed by a non-empty rest
# - or whitespace followed by a clause/correction starter so unpunctuated speech transcripts work while
#   sentences like "that was wrong of him" / "that was wrong to do" continue on as usual talk.
_NOTE_OPENER = (
    r"(?:i|you|we|it|he|she|they|actually|instead|meant|wanted|asked|said|should|please|because|no|not|wrong|next)"
    r"\b"
)
_MARK_RE = re.compile(
    rf"^\s*{_PHRASE}(?:"
    rf"\s*[.!]*\s*$"
    rf"|\s*[,.;:—–-]+\s*(?P<punct_note>.+?)\s*$"
    rf"|\s+(?P<space_note>{_NOTE_OPENER}.*?)\s*$"
    rf")",
    re.I | re.S,
)


@dataclass(frozen=True)
class Mark:
    """Parsed mark phrase and optional trailing explanation."""

    note: str


def parse_mark(text: str) -> Mark | None:
    """Return ``Mark`` when the whole sentence is a mark phrase (plus optional note); ``None`` otherwise."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    m = _MARK_RE.match(stripped)
    if m is None:
        return None
    raw_note = m.group("punct_note") or m.group("space_note") or ""
    return Mark(note=raw_note.strip())


def _plain(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+", text.lower())) + " "


def _repeats(text: str, fact: str) -> bool:
    needle = _plain(fact)
    return bool(needle.strip()) and needle in _plain(text)


def _code_version() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = out.stdout.strip()
    return sha if sha else "unknown"


def _private_dir(directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or (info.st_mode & 0o077):
        raise PermissionError(f"{directory} must be a directory that only this user can read")


def _safe_dir_or_none(directory: Path) -> bool:
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not (info.st_mode & 0o077)


def _unlink_regular(path: Path) -> bool:
    """Remove a regular file without following symlinks."""
    try:
        info = path.lstat()
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return True


def _read_json_nofollow(path: Path) -> dict[str, Any] | None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                return None
            raw = f.read()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _parse_iso(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(frozen=True)
class RecentTurn:
    """One recent turn kept in memory so a mark can capture it without ``debug.save_requests``.

    Private, off-the-record, or tainted turns keep empty ``heard``/``reply``/``tools`` and ``tainted=True`` so
    they block marking an older turn without holding sensitive words in memory.
    """

    ts: str
    at: float
    place: str
    device_id: str
    room: str
    person: str
    mode: str
    heard: str
    reply: str
    tools: tuple[str, ...]
    via: str
    outcome: str
    addressed: dict[str, Any] | None
    tainted: bool
    voice_known: bool
    may_leave_house: bool
    satellite: str
    turn_input: str
    guest: bool = False

    def as_dict(self, *, include_words: bool) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "heard": self.heard if include_words else "",
            "reply": self.reply if include_words else "",
            "tools": list(self.tools),
            "via": self.via,
            "input": self.turn_input,
            "outcome": self.outcome,
            "addressed": dict(self.addressed) if isinstance(self.addressed, dict) else None,
            "mode": self.mode,
            "voice_known": self.voice_known,
        }


class MarkedMoments:
    """Thread-safe in-memory recent turn ring and private on-disk store of marked moments."""

    def __init__(
        self,
        state_dir: Path,
        *,
        keep_days: int = KEEP_DAYS,
        max_files: int = MAX_FILES,
        max_bytes: int = MAX_TOTAL_BYTES,
        window_s: float = WINDOW_S,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        mono: Callable[[], float] = time.monotonic,
        code: str | None = None,
        every_s: float = 3600.0,
    ) -> None:
        self._state_dir = state_dir
        self._dir = state_dir / DIR_NAME
        self._scenes_dir = state_dir / SCENES_DIR_NAME
        self._keep_days = keep_days
        self._max_files = max_files
        self._max_bytes = max_bytes
        self._window_s = window_s
        self._now = now
        self._mono = mono
        self._code = _code_version() if code is None else code
        self._every_s = every_s
        self._lock = threading.Lock()
        self._recent: dict[str, deque[RecentTurn]] = {}
        self._stop = threading.Event()
        self._available = False
        try:
            _private_dir(self._dir)
            self._available = True
        except OSError as exc:
            log.warning("marked moments: unavailable (%s)", type(exc).__name__)

    @property
    def available(self) -> bool:
        return self._available

    @property
    def directory(self) -> Path:
        return self._dir

    @property
    def scenes_directory(self) -> Path:
        return self._scenes_dir

    def monotonic(self) -> float:
        return self._mono()

    def now_iso(self) -> str:
        return self._now().isoformat()

    def start(self) -> None:
        threading.Thread(target=self._run_expiry, daemon=True, name="marked-moments-expiry").start()

    def stop(self) -> None:
        self._stop.set()

    def _run_expiry(self) -> None:
        while True:
            try:
                self.prune()
            except OSError as exc:
                log.warning("marked moments expiry failed: %s", type(exc).__name__)
            if self._stop.wait(self._every_s):
                return

    def record(self, turn: RecentTurn) -> None:
        """Append a turn to its device's bounded in-memory ring."""
        with self._lock:
            buf = self._recent.get(turn.device_id)
            if buf is None:
                if len(self._recent) >= MAX_DEVICES:
                    self._recent.pop(next(iter(self._recent)))
                buf = deque(maxlen=MAX_RECENT_PER_DEVICE)
                self._recent[turn.device_id] = buf
            else:
                # Refresh insertion order so active devices stay in the bounded map.
                self._recent[turn.device_id] = self._recent.pop(turn.device_id)
            buf.append(turn)

    def _iter_files_locked(self) -> list[tuple[Path, str, int, datetime | None, dict[str, Any] | None]]:
        if not _safe_dir_or_none(self._dir):
            return []
        entries: list[tuple[Path, str, int, datetime | None, dict[str, Any] | None]] = []
        try:
            names = sorted(os.listdir(self._dir))
        except OSError:
            return []
        for name in names:
            found = _ID_FILE_RE.fullmatch(name)
            if not found:
                continue
            path = self._dir / name
            try:
                info = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            data = _read_json_nofollow(path)
            dt = _parse_iso(data.get("ts")) if data is not None else None
            if dt is None:
                dt = datetime.fromtimestamp(info.st_mtime, tz=UTC)
            entries.append((path, found[1], info.st_size, dt, data))
        return entries

    def _remove_scene_locked(self, moment_id: str) -> None:
        if not _safe_dir_or_none(self._scenes_dir):
            return
        _unlink_regular(self._scenes_dir / f"{moment_id}.yaml")

    def _prune_locked(self, now: datetime) -> int:
        cutoff = now - timedelta(days=self._keep_days)
        removed = 0
        kept: list[tuple[Path, str, int, datetime | None]] = []
        for path, moment_id, size, dt, _data in self._iter_files_locked():
            if dt is not None and dt < cutoff:
                if _unlink_regular(path):
                    self._remove_scene_locked(moment_id)
                    removed += 1
                continue
            kept.append((path, moment_id, size, dt))
        # Enforce count and byte caps by dropping oldest records first.
        kept.sort(key=lambda item: (item[3] or datetime.min.replace(tzinfo=UTC), item[0].name))
        total_bytes = sum(item[2] for item in kept)
        while kept and (len(kept) > self._max_files or total_bytes > self._max_bytes):
            path, moment_id, size, _dt = kept.pop(0)
            if _unlink_regular(path):
                self._remove_scene_locked(moment_id)
                total_bytes -= size
                removed += 1
        return removed

    def prune(self) -> int:
        """Delete expired or over-cap moment files and their matching local scenes."""
        with self._lock:
            return self._prune_locked(self._now())

    def _count_today_locked(self, person: str, now: datetime) -> int:
        who = person.strip().lower()
        if not who:
            return 0
        today = now.astimezone(UTC).date()
        count = 0
        for _path, _mid, _size, dt, data in self._iter_files_locked():
            if data is None or dt is None or dt.astimezone(UTC).date() != today:
                continue
            owner = data.get("person")
            if isinstance(owner, str) and owner.strip().lower() == who:
                count += 1
        return count

    def count_today(self, person: str) -> int:
        """Count moments saved today (UTC) for ``person``."""
        with self._lock:
            return self._count_today_locked(person, self._now())

    def save(
        self,
        *,
        device_id: str,
        place: str,
        room: str,
        person: str,
        role: str,
        note: str,
        include_words: bool,
        daily_limit: int,
        satellite: str,
        may_leave_house: bool,
    ) -> str | None:
        """Save the most recent turn (plus up to two prior turns) at ``device_id``/``place``.

        Returns the new 12-hex moment id, or ``None`` if nothing eligible can be saved.
        """
        if daily_limit <= 0:
            return None
        now_dt = self._now()
        now_mono = self._mono()
        who = person.strip().lower()
        with self._lock:
            if not self._available:
                return None
            try:
                _private_dir(self._dir)
            except OSError as exc:
                log.warning("marked moments: directory check failed (%s)", type(exc).__name__)
                return None
            self._prune_locked(now_dt)
            if who and self._count_today_locked(who, now_dt) >= daily_limit:
                return None
            buf = self._recent.get(device_id)
            if not buf:
                return None
            target = buf[-1]
            # Must be within 3 minutes, same place, not tainted/private/OTR, voice known, and owned by this speaker.
            if now_mono - target.at > self._window_s:
                return None
            if target.place != place:
                return None
            if target.tainted or target.mode != "normal" or not target.voice_known:
                return None
            if who:
                if target.person.strip().lower() != who:
                    return None
            elif target.person.strip():
                # An anonymous caller may never capture a named person's turn.
                return None

            selected: list[RecentTurn] = [target]
            for prev in list(buf)[-2::-1]:
                if len(selected) >= MAX_CONTEXT_TURNS:
                    break
                if (
                    prev.place != place
                    or prev.room != target.room
                    or prev.person.strip().lower() != target.person.strip().lower()
                    or prev.tainted
                    or prev.guest
                    or not prev.voice_known
                    or prev.mode != "normal"
                    or now_mono - prev.at > self._window_s
                ):
                    break
                selected.append(prev)
            selected.reverse()

            sat_kind = target.satellite if target.satellite in SATELLITE_KINDS else satellite
            can_leave = bool(may_leave_house and all(t.may_leave_house for t in selected))
            moment_id = secrets.token_hex(6)
            record = {
                "version": 1,
                "id": moment_id,
                "ts": now_dt.isoformat(),
                "place": place,
                "device_id": device_id,
                "room": room,
                "satellite": sat_kind,
                "person": person,
                "role": role,
                "may_leave_house": can_leave,
                "note": note if include_words else "",
                "code": self._code,
                "turns": [t.as_dict(include_words=include_words) for t in selected],
            }
            data = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(data) > self._max_bytes:
                return None

            # Make room before committing so disk usage never crosses the cap.
            existing = self._iter_files_locked()
            existing.sort(key=lambda item: (item[3] or datetime.min.replace(tzinfo=UTC), item[0].name))
            total_bytes = sum(item[2] for item in existing)
            count = len(existing)
            while existing and (count + 1 > self._max_files or total_bytes + len(data) > self._max_bytes):
                path, old_id, size, _dt, _data = existing.pop(0)
                if _unlink_regular(path):
                    self._remove_scene_locked(old_id)
                    total_bytes -= size
                    count -= 1
            if count + 1 > self._max_files or total_bytes + len(data) > self._max_bytes:
                return None

            tmp_path = self._dir / f".{moment_id}.{secrets.token_hex(4)}.tmp"
            final_path = self._dir / f"{moment_id}.json"
            try:
                fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                try:
                    with os.fdopen(fd, "wb") as out:
                        os.fchmod(out.fileno(), 0o600)
                        out.write(data)
                        out.flush()
                        os.fsync(out.fileno())
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
                os.replace(tmp_path, final_path)
            except OSError as exc:
                tmp_path.unlink(missing_ok=True)
                log.warning("marked moments: write failed (%s)", type(exc).__name__)
                return None
            return moment_id

    def find_matching(self, people: Collection[str], what: str) -> list[str]:
        """Return matching texts (notes or utterances) from ``people``'s moments or recent turns."""
        from onmysayso_memory.memory import fts_query, words

        owners = {p.strip().lower() for p in people if isinstance(p, str) and p.strip()}
        query_words = words(fts_query(what).replace('"', "").replace(" OR ", " "))
        if not owners or not query_words:
            return []
        found: list[str] = []

        def _hit(text: str) -> bool:
            return bool(text) and bool(query_words & words(text))

        with self._lock:
            for buf in self._recent.values():
                for t in buf:
                    if t.person.strip().lower() in owners:
                        if _hit(t.heard):
                            found.append(t.heard)
                        elif _hit(t.reply):
                            found.append(t.reply)
            for _path, _mid, _size, _dt, data in self._iter_files_locked():
                if data is None:
                    continue
                owner = data.get("person")
                if not isinstance(owner, str) or owner.strip().lower() not in owners:
                    continue
                note = str(data.get("note") or "")
                if _hit(note):
                    found.append(note)
                turns = data.get("turns")
                if isinstance(turns, list):
                    for item in turns:
                        if not isinstance(item, dict):
                            continue
                        heard = str(item.get("heard") or "")
                        reply = str(item.get("reply") or "")
                        if _hit(heard):
                            found.append(heard)
                        elif _hit(reply):
                            found.append(reply)
        return list(dict.fromkeys(found))

    def delete_matching(self, people: Collection[str], texts: Collection[str]) -> int:
        """Delete moments (and matching local scenes) belonging to ``people`` whose words match ``texts``."""
        owners = {p.strip().lower() for p in people if isinstance(p, str) and p.strip()}
        needles = [t for t in texts if isinstance(t, str) and t.strip()]
        if not owners or not needles:
            return 0
        removed = 0
        with self._lock:
            # Drop matching in-memory turns too so a later mark cannot re-save deleted words.
            for device_id, buf in list(self._recent.items()):
                kept = deque(
                    (
                        t
                        for t in buf
                        if not (
                            t.person.strip().lower() in owners
                            and any(_repeats(t.heard, n) or _repeats(t.reply, n) for n in needles)
                        )
                    ),
                    maxlen=buf.maxlen,
                )
                self._recent[device_id] = kept

            for path, moment_id, _size, _dt, data in self._iter_files_locked():
                if data is None:
                    continue
                owner = data.get("person")
                if not isinstance(owner, str) or owner.strip().lower() not in owners:
                    continue
                haystacks = [str(data.get("note") or "")]
                turns = data.get("turns")
                if isinstance(turns, list):
                    for item in turns:
                        if isinstance(item, dict):
                            haystacks.append(str(item.get("heard") or ""))
                            haystacks.append(str(item.get("reply") or ""))
                if any(_repeats(h, n) for h in haystacks for n in needles):
                    if _unlink_regular(path):
                        self._remove_scene_locked(moment_id)
                        removed += 1
        return removed

    def delete_person(self, person: str) -> int:
        """Delete every recent turn, saved moment, and matching local scene belonging to ``person``."""
        who = person.strip().lower()
        if not who:
            return 0
        removed = 0
        with self._lock:
            for device_id, buf in list(self._recent.items()):
                kept = deque(
                    (t for t in buf if t.person.strip().lower() != who),
                    maxlen=buf.maxlen,
                )
                removed += len(buf) - len(kept)
                self._recent[device_id] = kept
            for path, moment_id, _size, _dt, data in self._iter_files_locked():
                if data is None:
                    continue
                owner = data.get("person")
                if isinstance(owner, str) and owner.strip().lower() == who:
                    if _unlink_regular(path):
                        self._remove_scene_locked(moment_id)
                        removed += 1
        return removed
