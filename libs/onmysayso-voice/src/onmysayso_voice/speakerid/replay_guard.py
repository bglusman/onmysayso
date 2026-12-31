"""Irreversible perceptual audio fingerprinting to block replayed sensitive commands.

Privacy invariant: raw PCM is NEVER persisted. Only salted, truncated BLAKE2b hashes of
spectrogram-peak pairs (constellation hashes) and timestamps are kept, scoped per
``(device_id, speaker_id)`` with a rolling TTL and bounded entry cap.

Pure numpy + stdlib; zero external dependencies.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from onmysayso_voice.speakerid.windows import MODEL_RATE

DEFAULT_TTL_S = 90 * 86400.0
DEFAULT_MAX_ENTRIES = 500
DEFAULT_MATCH_RATIO = 0.15
DEFAULT_MIN_MATCHED_HASHES = 8
MIN_SAMPLES = 4000  # 0.25 s at 16 kHz
MAX_DURATION_S = 30.0
MAX_SAMPLES = int(MAX_DURATION_S * MODEL_RATE)
_MAX_TIMES_PER_HASH = 64

# Constellation parameters tuned for 16 kHz speech.
_FRAME_LEN = 512
_HOP_LEN = 160  # 10 ms hop
_MIN_BIN = 6  # ~187 Hz (above rumble/mains hum)
_MAX_BIN = 160  # 5000 Hz (most intelligible speech formants/consonants)
_FREQ_BANDS = 6
_FANOUT = 4
_MIN_DT = 2  # 20 ms
_MAX_DT = 28  # 280 ms
_DYNAMIC_RANGE_DB = 28.0
_MAX_PEAKS_PER_SECOND = 40


@dataclass(frozen=True)
class ReplayCheck:
    """Outcome of checking one sensitive command against prior fingerprints."""

    replayed: bool
    match_score: float
    matched_hashes: int
    total_hashes: int
    matched_age_s: float | None = None


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    """Decode little-endian int16 PCM bytes to float32 in ``[-1, 1]``."""
    trimmed = pcm[: len(pcm) // 2 * 2]
    if not trimmed:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(trimmed, "<i2").astype(np.float32) / 32768.0


def _stft_log_mag(samples: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"expected 1D audio array, got shape {arr.shape}")
    if len(arr) < _FRAME_LEN or not bool(np.all(np.isfinite(arr))):
        return np.empty((0, _MAX_BIN - _MIN_BIN), dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        return np.empty((0, _MAX_BIN - _MIN_BIN), dtype=np.float32)
    norm = arr / peak
    window = np.hanning(_FRAME_LEN).astype(np.float32)
    n_frames = 1 + (len(norm) - _FRAME_LEN) // _HOP_LEN
    strides = (norm.strides[0] * _HOP_LEN, norm.strides[0])
    frames = np.lib.stride_tricks.as_strided(norm, shape=(n_frames, _FRAME_LEN), strides=strides)
    spec = np.abs(np.fft.rfft(frames * window, axis=1))[:, _MIN_BIN:_MAX_BIN]
    return 20.0 * np.log10(np.maximum(spec, 1e-6))


def _pick_peaks(log_mag: np.ndarray) -> list[tuple[int, int]]:
    """Pick strong 2D local spectrogram peaks per frequency band, capped per second for noise resilience."""
    n_frames, n_bins = log_mag.shape
    if n_frames < 3:
        return []
    floor = float(np.max(log_mag)) - _DYNAMIC_RANGE_DB
    band_edges = np.linspace(0, n_bins, _FREQ_BANDS + 1, dtype=int)
    raw: list[tuple[int, int, float]] = []
    for t in range(1, n_frames - 1):
        row = log_mag[t]
        for b in range(_FREQ_BANDS):
            lo, hi = int(band_edges[b]), int(band_edges[b + 1])
            if hi <= lo:
                continue
            rel = int(np.argmax(row[lo:hi]))
            f = lo + rel
            val = float(row[f])
            if val < floor:
                continue
            # Local maximum in a 3x3 neighborhood filters out steady tones and broadband noise ripples.
            f_lo, f_hi = max(0, f - 1), min(n_bins, f + 2)
            patch = log_mag[t - 1 : t + 2, f_lo:f_hi]
            if val >= float(np.max(patch)) and val > float(log_mag[t + 1, f]):
                raw.append((t, f, val))
    # Keep the strongest landmarks per utterance so broadband noise cannot flood the constellation.
    cap = max(8, int((n_frames * _HOP_LEN / MODEL_RATE) * _MAX_PEAKS_PER_SECOND))
    if len(raw) > cap:
        raw.sort(key=lambda p: p[2], reverse=True)
        raw = raw[:cap]
    raw.sort(key=lambda p: (p[0], p[1]))
    return [(t, f) for t, f, _ in raw]


def _hash_pair(f1: int, f2: int, dt: int, salt: bytes) -> int:
    # Quantize frequency bins by 3 (~94 Hz) and dt by 2 frames (20 ms) for jitter/noise tolerance.
    payload = f"{f1 // 3}:{f2 // 3}:{dt // 2}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=4, key=salt).digest()
    return int.from_bytes(digest, "big")


def _validate_salt(salt: bytes) -> None:
    if not 16 <= len(salt) <= 64:
        raise ValueError("salt must be between 16 and 64 bytes")


def fingerprint_samples(samples: np.ndarray, *, salt: bytes, sample_rate: int = MODEL_RATE) -> dict[int, list[int]]:
    """Return ``{hash_int: [anchor_frame, ...]}`` for ``samples`` (no raw audio retained)."""
    if sample_rate != MODEL_RATE:
        raise ValueError(f"expected sample_rate={MODEL_RATE}, got {sample_rate}")
    _validate_salt(salt)
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"expected 1D audio array, got shape {arr.shape}")
    if len(arr) > MAX_SAMPLES:
        raise ValueError(f"audio exceeds max duration of {MAX_DURATION_S:.0f}s")
    if len(arr) < MIN_SAMPLES:
        return {}
    log_mag = _stft_log_mag(arr)
    peaks = _pick_peaks(log_mag)
    if len(peaks) < 2:
        return {}
    hashes: dict[int, list[int]] = {}
    n_peaks = len(peaks)
    for i, (t1, f1) in enumerate(peaks):
        paired = 0
        for j in range(i + 1, n_peaks):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt < _MIN_DT:
                continue
            if dt > _MAX_DT:
                break
            h = _hash_pair(f1, f2, dt, salt)
            bucket = hashes.setdefault(h, [])
            if (not bucket or bucket[-1] != t1) and len(bucket) < _MAX_TIMES_PER_HASH:
                bucket.append(t1)
            paired += 1
            if paired >= _FANOUT:
                break
    return hashes


def _aligned_overlap(query: dict[int, list[int]], ref: dict[int, list[int]]) -> int:
    """Count distinct matched query occurrences sharing the modal frame-offset alignment."""
    # Map each centered 40 ms offset bucket to the set of matched (hash, query_time) pairs so
    # repeated tonal hashes cannot inflate match_score above 1.0 via Cartesian products.
    buckets: dict[int, set[tuple[int, int]]] = {}
    for h, q_times in query.items():
        r_times = ref.get(h)
        if not r_times:
            continue
        for qt in q_times:
            for rt in r_times:
                b = round((qt - rt) / 4.0)
                buckets.setdefault(b, set()).add((h, qt))
    if not buckets:
        return 0
    return max(len(pairs) for pairs in buckets.values())


@dataclass(frozen=True)
class _Entry:
    entry_id: int
    device_id: str
    speaker_id: str
    created_at: float
    hashes: dict[int, list[int]]


def _encode_hashes(hashes: dict[int, list[int]]) -> bytes:
    # Compact binary encoding: [hash:u32, count:u16, times:u16...]
    parts: list[bytes] = []
    for h, times in hashes.items():
        capped = times[:64]
        parts.append(int(h).to_bytes(4, "big"))
        parts.append(len(capped).to_bytes(2, "big"))
        for t in capped:
            parts.append(min(max(int(t), 0), 65535).to_bytes(2, "big"))
    return b"".join(parts)


def _decode_hashes(blob: bytes) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    i = 0
    n = len(blob)
    while i + 6 <= n:
        h = int.from_bytes(blob[i : i + 4], "big")
        count = int.from_bytes(blob[i + 4 : i + 6], "big")
        i += 6
        end = i + count * 2
        if end > n:
            break
        out[h] = [int.from_bytes(blob[i + k * 2 : i + k * 2 + 2], "big") for k in range(count)]
        i = end
    return out


class ReplayGuard:
    """Per-``(device_id, speaker_id)`` ring of irreversible command fingerprints with rolling TTL."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        salt: bytes | None = None,
        ttl_s: float = DEFAULT_TTL_S,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        match_ratio: float = DEFAULT_MATCH_RATIO,
        min_matched_hashes: int = DEFAULT_MIN_MATCHED_HASHES,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if not 0.0 < match_ratio <= 1.0:
            raise ValueError("match_ratio must be in (0, 1]")
        if min_matched_hashes <= 0:
            raise ValueError("min_matched_hashes must be positive")
        if salt is not None:
            _validate_salt(salt)
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._match_ratio = match_ratio
        self._min_matched_hashes = min_matched_hashes
        self._clock = clock
        self._db_path = db_path
        self._conn = sqlite3.connect(str(db_path) if db_path is not None else ":memory:")
        self._init_schema()
        row = self._conn.execute("SELECT value FROM meta WHERE key='salt'").fetchone()
        if salt is not None:
            if row is not None and bytes(row[0]) != salt:
                self._conn.close()
                raise ValueError("provided salt does not match existing replay guard database salt")
            self._salt = salt
            if row is None:
                self._conn.execute("INSERT INTO meta(key, value) VALUES('salt', ?)", (salt,))
                self._conn.commit()
        elif row is not None:
            self._salt = bytes(row[0])
        else:
            self._salt = secrets.token_bytes(32)
            self._conn.execute("INSERT INTO meta(key, value) VALUES('salt', ?)", (self._salt,))
            self._conn.commit()

    def _init_schema(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value BLOB NOT NULL)"
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS fingerprints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                speaker_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                hashes BLOB NOT NULL
            )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fp_scope ON fingerprints(device_id, speaker_id, created_at)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _prune(self, *, now: float, device_id: str | None = None, speaker_id: str | None = None) -> None:
        cutoff = now - self._ttl_s
        self._conn.execute("DELETE FROM fingerprints WHERE created_at < ?", (cutoff,))
        if device_id is not None and speaker_id is not None:
            # Enforce max_entries strictly per (device_id, speaker_id) so one noisy scope cannot evict others.
            self._conn.execute(
                """DELETE FROM fingerprints
                   WHERE device_id = ? AND speaker_id = ? AND id NOT IN (
                       SELECT id FROM fingerprints
                       WHERE device_id = ? AND speaker_id = ?
                       ORDER BY created_at DESC, id DESC LIMIT ?
                   )""",
                (device_id, speaker_id, device_id, speaker_id, self._max_entries),
            )
        self._conn.commit()

    def _entries_for(self, device_id: str, speaker_id: str) -> list[_Entry]:
        rows = self._conn.execute(
            "SELECT id, device_id, speaker_id, created_at, hashes FROM fingerprints "
            "WHERE device_id = ? AND speaker_id = ? ORDER BY created_at DESC",
            (device_id, speaker_id),
        ).fetchall()
        return [_Entry(r[0], r[1], r[2], float(r[3]), _decode_hashes(bytes(r[4]))) for r in rows]

    def check_and_record(
        self,
        pcm: bytes | bytearray | memoryview | np.ndarray,
        *,
        device_id: str,
        speaker_id: str,
        record: bool = True,
    ) -> ReplayCheck:
        """Check whether ``pcm`` matches a prior sensitive command; record only when novel."""
        now = self._clock()
        self._prune(now=now, device_id=device_id, speaker_id=speaker_id)
        if isinstance(pcm, (bytes, bytearray, memoryview)):
            samples = pcm16_to_float(bytes(pcm))
        else:
            samples = np.asarray(pcm, dtype=np.float32)
        query = fingerprint_samples(samples, salt=self._salt)
        total = sum(len(v) for v in query.values())
        if total < self._min_matched_hashes:
            return ReplayCheck(replayed=False, match_score=0.0, matched_hashes=0, total_hashes=total)

        best_ratio = 0.0
        best_hits = 0
        best_age: float | None = None
        for entry in self._entries_for(device_id, speaker_id):
            ref_total = sum(len(v) for v in entry.hashes.values())
            denom = min(total, ref_total)
            if denom == 0:
                continue
            hits = _aligned_overlap(query, entry.hashes)
            ratio = min(1.0, hits / denom)
            if hits > best_hits or (hits == best_hits and ratio > best_ratio):
                best_hits = hits
                best_ratio = ratio
                best_age = max(0.0, now - entry.created_at)

        replayed = best_hits >= self._min_matched_hashes and best_ratio >= self._match_ratio
        if not replayed and record:
            self._conn.execute(
                "INSERT INTO fingerprints(device_id, speaker_id, created_at, hashes) VALUES (?, ?, ?, ?)",
                (device_id, speaker_id, now, _encode_hashes(query)),
            )
            self._conn.commit()
            self._prune(now=now, device_id=device_id, speaker_id=speaker_id)
        return ReplayCheck(
            replayed=replayed,
            match_score=best_ratio,
            matched_hashes=best_hits,
            total_hashes=total,
            matched_age_s=best_age if replayed else None,
        )

    def entry_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM fingerprints").fetchone()
        return int(row[0]) if row is not None else 0
