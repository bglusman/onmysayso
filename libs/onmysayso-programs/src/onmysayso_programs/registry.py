"""Thread-safe cancellation registry for active programs, keyed by device."""

from __future__ import annotations

import threading


class ActiveProgramRegistry:
    """Tracks in-flight program cancel events by device key so a barge-in or stop cancels them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_token = 0
        self._entries: dict[str, dict[int, threading.Event]] = {}

    @staticmethod
    def _norm(key: str) -> str:
        return key or "default"

    def register(self, key: str, event: threading.Event) -> int:
        """Register ``event`` under ``key`` and return a unique token for ``unregister``."""
        k = self._norm(key)
        with self._lock:
            self._next_token += 1
            token = self._next_token
            self._entries.setdefault(k, {})[token] = event
            return token

    def unregister(self, key: str, token: int) -> None:
        """Remove only the entry for ``token`` under ``key`` (never clobbers a newer turn)."""
        k = self._norm(key)
        with self._lock:
            bucket = self._entries.get(k)
            if bucket is None:
                return
            bucket.pop(token, None)
            if not bucket:
                self._entries.pop(k, None)

    def cancel(self, key: str) -> int:
        """Signal and remove all active cancel events for ``key``; return how many were cancelled."""
        k = self._norm(key)
        with self._lock:
            bucket = self._entries.pop(k, None)
        if not bucket:
            return 0
        for ev in bucket.values():
            ev.set()
        return len(bucket)

    def cancel_all(self) -> int:
        """Signal and remove all active cancel events across all keys (for shutdown)."""
        with self._lock:
            events = [ev for bucket in self._entries.values() for ev in bucket.values()]
            self._entries.clear()
        for ev in events:
            ev.set()
        return len(events)

    def active_count(self, key: str | None = None) -> int:
        """Count currently registered entries (overall, or for one key)."""
        with self._lock:
            if key is not None:
                return len(self._entries.get(self._norm(key), ()))
            return sum(len(bucket) for bucket in self._entries.values())
