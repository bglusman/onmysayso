"""Short-lived, session-bound stream grants for satellite playback.

The core hands a satellite an opaque ``/stream/<token>`` path instead of an upstream music or audiobook URL.
Upstream credentials, API keys, and hostnames never leave this process or appear in a protocol message or log.
No network calls happen here: each source supplies a ``StreamChunkSource`` opener from an already-allowed module.
"""

from __future__ import annotations

import hmac
import logging
import secrets
import struct
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger(__name__)

DEFAULT_STREAM_TTL_S = 3600.0
DEFAULT_CHUNK_SIZE = 16384
STOP_REPORT_GRACE_S = 5.0


class StreamChunkSource(Protocol):
    content_type: str

    def iter_chunks(self, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]: ...

    def close(self) -> None: ...


class IterableStreamSource:
    """Wrap any byte chunk iterable (generated tone, in-memory WAV, ebook TTS) as a ``StreamChunkSource``."""

    def __init__(self, chunks: Iterable[bytes], content_type: str = "audio/wav",
                 *, on_close: Callable[[], None] | None = None) -> None:
        self._chunks = chunks
        self.content_type = content_type
        self._on_close = on_close
        self._closed = False

    def iter_chunks(self, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]:
        for chunk in self._chunks:
            if self._closed:
                return
            if not chunk:
                continue
            for i in range(0, len(chunk), chunk_size):
                if self._closed:
                    return
                yield chunk[i:i + chunk_size]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._on_close is not None:
                self._on_close()


class RangedFile:
    """A file on a server as something to read and seek in, fetched a block at a time: ``fetch(start, length)`` gives the bytes
    and the size of the whole. A long pause holds no connection open, and a place in the middle needs nothing before it."""

    def __init__(self, fetch: Callable[[int, int], tuple[bytes, int]], block: int = 512 * 1024) -> None:
        self._fetch, self._block = fetch, block
        self._at, self._start, self._data = 0, 0, b""
        self._closed = False
        self._data, self._size = fetch(0, block)

    def close(self) -> None:
        self._closed = True

    def read(self, n: int = -1) -> bytes:
        if self._closed or self._at >= self._size or n == 0:
            return b""
        if not self._start <= self._at < self._start + len(self._data):
            if self._closed:
                return b""
            self._start = self._at
            self._data, self._size = self._fetch(self._at, self._block)
        off = self._at - self._start
        out = self._data[off:] if n < 0 else self._data[off:off + n]
        self._at += len(out)
        return out

    def seek(self, to: int, whence: int = 0) -> int:
        self._at = max(0, to + (0 if whence == 0 else self._at if whence == 1 else self._size))
        return self._at

    def tell(self) -> int:
        return self._at

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True


def wav_from(file: Any, seek_s: float = 0.0, rate: int = 44100) -> Iterator[bytes]:
    """The sound of ``file`` from ``seek_s`` on as one plain WAV: any satellite can play that from its first byte, where an
    audiobook (m4b) may keep its index at the end and would have to be decoded up to the place."""
    import av

    container: Any = av.open(file, mode="r")
    try:
        track = next((s for s in container.streams if s.type == "audio"), None)
        if track is None:
            raise ValueError("no sound in this file")
        if seek_s > 0:
            container.seek(int(seek_s * av.time_base))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        skip: int | None = None if seek_s > 0 else 0  # a seek lands on the packet before the place
        yield wav_stream_header(rate)
        for frame in container.decode(track):
            if skip is None:
                skip = max(0, round((seek_s - float(frame.time or 0.0)) * rate)) * 2
            for piece in resampler.resample(frame):
                pcm = piece.to_ndarray().tobytes()
                if len(pcm) > skip:
                    yield pcm[skip:]
                skip = max(0, skip - len(pcm))
        yield from (piece.to_ndarray().tobytes() for piece in resampler.resample(None))
    finally:
        container.close()


def wav_stream_header(sample_rate: int, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """WAV header with data length 0 (streaming / unknown length), matching ESPHome's audio server."""
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    return (
        b"RIFF" + struct.pack("<I", 0) + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample)
        + b"data" + struct.pack("<I", 0)
    )


StateCallback = Callable[[str, float | None, int | None, str | None], None]


@dataclass
class StreamGrant:
    """One active stream token bound to a single satellite session."""

    token: str = field(repr=False)
    stream_id: str
    session_id: str
    device_id: str
    kind: str
    title: str
    open_stream: Callable[[], StreamChunkSource] = field(repr=False)
    expires_at: float
    content_type: str | None = None
    seek_s: float = 0.0
    duration_s: float = 0.0
    track_start_s: float = 0.0
    item_id: str = ""
    on_state: StateCallback | None = field(default=None, repr=False)
    ended_check: Callable[[float], bool] | None = field(default=None, repr=False)
    state: str = "created"
    position_s: float = 0.0
    volume: int | None = None
    answered: threading.Event = field(default_factory=threading.Event, repr=False)  # the satellite said whether it plays
    _active_sources: list[StreamChunkSource] = field(default_factory=list, repr=False)

    @property
    def path(self) -> str:
        return f"/stream/{self.token}"

    def close_sources(self) -> None:
        sources, self._active_sources = self._active_sources, []
        for src in sources:
            try:
                src.close()
            except Exception as exc:  # noqa: BLE001 - closing a stream must not raise
                log.warning("stream close error: %s", type(exc).__name__)


class StreamRegistry:
    """Thread-safe map from opaque ``/stream/<token>`` tokens to session-bound ``StreamGrant`` records."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, default_ttl_s: float = DEFAULT_STREAM_TTL_S) -> None:
        self._clock = clock
        self._default_ttl_s = default_ttl_s
        self._lock = threading.Lock()
        self._by_token: dict[str, StreamGrant] = {}
        self._by_id: dict[str, str] = {}
        self._session_stream: dict[str, str] = {}
        self._awaiting_final: dict[str, tuple[str, StateCallback, float]] = {}  # stream_id -> (session_id, cb, expires_at)

    def _purge_expired_locked(self) -> list[StreamGrant]:
        now = self._clock()
        self._awaiting_final = {sid: info for sid, info in self._awaiting_final.items() if info[2] > now}
        # A stream that was opened in time goes on (a book lasts longer than its address) until it is replaced or its session ends.
        expired = [tok for tok, g in self._by_token.items() if g.expires_at <= now and not g._active_sources]
        dropped: list[StreamGrant] = []
        for tok in expired:
            dropped.append(self._remove_locked(tok))
        return dropped

    def _remove_locked(self, token: str) -> StreamGrant:
        grant = self._by_token.pop(token)
        self._by_id.pop(grant.stream_id, None)
        if self._session_stream.get(grant.session_id) == grant.stream_id:
            self._session_stream.pop(grant.session_id, None)
        return grant

    def register(
        self,
        *,
        session_id: str,
        device_id: str,
        kind: str,
        title: str,
        open_stream: Callable[[], StreamChunkSource],
        content_type: str | None = None,
        seek_s: float = 0.0,
        duration_s: float = 0.0,
        track_start_s: float = 0.0,
        item_id: str = "",
        volume: int | None = None,
        ttl_s: float | None = None,
        on_state: StateCallback | None = None,
        ended_check: Callable[[float], bool] | None = None,
        replace_session: bool = True,
    ) -> StreamGrant:
        token = secrets.token_urlsafe(32)
        stream_id = f"st-{secrets.token_hex(8)}"
        grant = StreamGrant(
            token=token,
            stream_id=stream_id,
            session_id=session_id,
            device_id=device_id,
            kind=kind,
            title=title,
            open_stream=open_stream,
            expires_at=self._clock() + (self._default_ttl_s if ttl_s is None else ttl_s),
            content_type=content_type,
            seek_s=max(0.0, seek_s),
            duration_s=max(0.0, duration_s),
            track_start_s=max(0.0, track_start_s),
            item_id=item_id,
            volume=volume,
            on_state=on_state,
            ended_check=ended_check,
            position_s=max(0.0, seek_s),
        )
        dropped: list[StreamGrant] = []
        with self._lock:
            dropped.extend(self._purge_expired_locked())
            if replace_session and (prev_id := self._session_stream.get(session_id)) is not None:
                if (prev_tok := self._by_id.get(prev_id)) is not None:
                    dropped.append(self._remove_locked(prev_tok))
            self._by_token[token] = grant
            self._by_id[stream_id] = token
            self._session_stream[session_id] = stream_id
        for old in dropped:
            old.close_sources()
        return grant

    def open(self, token: str) -> tuple[str, StreamChunkSource] | None:
        """Open a stream for an HTTP GET ``/stream/<token>`` request. Returns None for unknown, expired or revoked tokens."""
        if not token or not isinstance(token, str) or not token.isascii():
            return None
        dropped: list[StreamGrant] = []
        grant: StreamGrant | None = None
        with self._lock:
            dropped.extend(self._purge_expired_locked())
            for cand_tok, cand in self._by_token.items():
                if hmac.compare_digest(cand_tok, token):
                    grant = cand
                    break
        for old in dropped:
            old.close_sources()
        if grant is None or grant.expires_at <= self._clock():
            return None
        try:
            src = grant.open_stream()
        except Exception as exc:  # noqa: BLE001 - never leak upstream URL or credentials
            log.warning("stream open failed for %s: %s", grant.stream_id, type(exc).__name__)
            return None
        with self._lock:
            if self._by_token.get(grant.token) is not grant:
                revoked = True
            else:
                revoked = False
                grant._active_sources.append(src)
        if revoked:
            src.close()
            return None
        return (src.content_type or grant.content_type or "application/octet-stream"), src

    def active_for_session(self, session_id: str) -> StreamGrant | None:
        with self._lock:
            self._purge_expired_locked()
            sid = self._session_stream.get(session_id)
            tok = self._by_id.get(sid) if sid is not None else None
            return self._by_token.get(tok) if tok is not None else None

    def get(self, stream_id: str) -> StreamGrant | None:
        with self._lock:
            self._purge_expired_locked()
            tok = self._by_id.get(stream_id)
            return self._by_token.get(tok) if tok is not None else None

    def revoke(self, stream_id: str, *, keep_report_s: float = 0.0) -> StreamGrant | None:
        with self._lock:
            tok = self._by_id.get(stream_id)
            grant = self._remove_locked(tok) if tok is not None else None
            if grant is not None and keep_report_s > 0 and grant.on_state is not None:
                self._awaiting_final[stream_id] = (grant.session_id, grant.on_state, self._clock() + keep_report_s)
        if grant is not None:
            grant.close_sources()
        return grant

    def active_grants(self) -> list[StreamGrant]:
        with self._lock:
            self._purge_expired_locked()
            return list(self._by_token.values())

    def revoke_session(self, session_id: str) -> list[StreamGrant]:
        with self._lock:
            tokens = [tok for tok, g in self._by_token.items() if g.session_id == session_id]
            grants = [self._remove_locked(tok) for tok in tokens]
            self._awaiting_final = {sid: info for sid, info in self._awaiting_final.items() if info[0] != session_id}
        for grant in grants:
            grant.close_sources()
        return grants

    def report_state(
        self,
        session_id: str,
        stream_id: str,
        state: str,
        position_s: float | None = None,
        volume: int | None = None,
        detail: str | None = None,
    ) -> bool:
        """Accept a ``stream.state`` update ONLY from the session that owns ``stream_id``."""
        final_cb: StateCallback | None = None
        cb: StateCallback | None = None
        pos = 0.0
        vol: int | None = None
        with self._lock:
            self._purge_expired_locked()
            tok = self._by_id.get(stream_id)
            grant = self._by_token.get(tok) if tok is not None else None
            if grant is None:
                pending = self._awaiting_final.get(stream_id)
                if pending is None or pending[0] != session_id:
                    return False
                if state in ("stopped", "ended", "error", "paused"):
                    self._awaiting_final.pop(stream_id, None)
                final_cb = pending[1]
            elif grant.session_id != session_id:
                return False
            else:
                if position_s is not None:
                    grant.position_s = max(0.0, float(position_s))
                if volume is not None:
                    grant.volume = max(0, min(100, int(volume)))
                if state == "ended" and grant.ended_check is not None and not grant.ended_check(grant.position_s):
                    state = "stopped"
                grant.state = state
                grant.answered.set()
                cb = grant.on_state
                pos = grant.position_s
                vol = grant.volume
        if final_cb is not None:
            pos_val = max(0.0, float(position_s)) if position_s is not None else None
            final_cb("stopped" if state == "ended" else state, pos_val, volume, detail)
            return True
        if cb is not None:
            cb(state, pos, vol, detail)
        if state in ("ended", "stopped", "error"):
            self.revoke(stream_id)
        return True

    def count(self) -> int:
        with self._lock:
            self._purge_expired_locked()
            return len(self._by_token)
