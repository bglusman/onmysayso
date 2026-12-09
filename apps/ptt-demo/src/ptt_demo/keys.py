"""Terminal push-to-talk key handling: hold detection from key-repeat timing, macOS repeat windows."""

from __future__ import annotations


class HoldDetector:
    """Detect press and release of a held key from terminal auto-repeat, without Accessibility permission.

    A terminal only sees key *presses*; holding a key produces the first character, then (after the macOS
    initial-repeat delay) a stream of repeats. The key counts as released when no repeat arrives within
    ``initial_s`` after the first press or ``repeat_s`` after any later repeat.
    """

    def __init__(self, initial_s: float = 0.6, repeat_s: float = 0.15) -> None:
        self.initial_s, self.repeat_s = initial_s, repeat_s
        self.down_at: float | None = None
        self.last: float | None = None
        self.repeats = 0

    @property
    def held(self) -> bool:
        return self.down_at is not None

    def key(self, now: float) -> str | None:
        """Feed one key event; returns "press" on the first event of a hold."""
        if self.down_at is None:
            self.down_at, self.last, self.repeats = now, now, 0
            return "press"
        self.last = now
        self.repeats += 1
        return None

    def tick(self, now: float) -> str | None:
        """Call periodically; returns "release" once the repeat stream has stopped."""
        if self.down_at is None or self.last is None:
            return None
        window = self.initial_s if self.repeats == 0 else self.repeat_s
        if now - self.last > window:
            self.down_at = self.last = None
            return "release"
        return None


def macos_repeat_windows(initial_ticks: int | None, repeat_ticks: int | None) -> tuple[float, float]:
    """Release windows from `defaults read -g InitialKeyRepeat/KeyRepeat` (units of 15 ms), with margin."""
    initial = (initial_ticks if initial_ticks else 25) * 0.015  # macOS default 25 -> 375 ms
    repeat = (repeat_ticks if repeat_ticks else 6) * 0.015  # default 6 -> 90 ms
    return initial + 0.15, max(repeat * 2.0, 0.08)
